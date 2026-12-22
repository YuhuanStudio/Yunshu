"""CPU checks of the Qwen4 fused-HC prefill loop's routing (the kernels themselves need a tensor-unit GPU)."""

from __future__ import annotations

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen4.kernels import hc_prefill


class _Model:
    fa_idx = 0
    ssm_idx = 0
    layers: list = []

    def embed_tokens(self, ids):
        return mx.zeros((*ids.shape, 8), dtype=mx.bfloat16)


@pytest.fixture
def original(monkeypatch):
    calls = []

    def fake(
        self, inputs, inputs_embeds, mask, cache, position_ids, capture, sink, **kw
    ):
        calls.append((capture, sink, kw))
        return "original"

    monkeypatch.setitem(hc_prefill._STATE, "original", fake)
    return calls


def test_hc_write_is_upstreams_residual_write():
    hyper = mx.arange(3 * 8, dtype=mx.float32).reshape(1, 3, 8)
    branch = mx.ones((1, 3, 2))
    gate = mx.full((1, 3, 4), 2.0)
    out = hc_prefill._hc_write(hyper, branch, gate)
    assert out.shape == hyper.shape
    assert mx.allclose(out, hyper + 2.0).item()


@pytest.mark.parametrize(
    "ids, kwargs",
    [
        (mx.zeros((1, 32), dtype=mx.int32), {}),  # a short tail
        (mx.zeros((2, 128), dtype=mx.int32), {}),  # batched rows
        (
            mx.zeros((1, 128), dtype=mx.int32),
            {"capture_layer_ids": [3]},
        ),  # layer captures
    ],
)
def test_unsupported_calls_take_upstream(original, ids, kwargs):
    model = _Model()
    out = hc_prefill._call(model, ids, None, None, [object()], None, **kwargs)
    assert out == "original" and len(original) == 1


def test_no_cache_takes_upstream(original):
    out = hc_prefill._call(_Model(), mx.zeros((1, 128), dtype=mx.int32))
    assert out == "original"


def test_disagreement_is_loud_and_drops_fused_path(monkeypatch, caplog):
    from yunshu_engine import engagement, fallbacks

    class Module:
        pass

    ref = (mx.ones((2, 4)), mx.ones((2, 4)), mx.ones((2, 4)))
    bad = (mx.ones((2, 4)) * 1.5, ref[1], ref[2])
    monkeypatch.setattr(hc_prefill, "forward", lambda *a: bad)
    monkeypatch.setattr(hc_prefill, "_reference", lambda *a: ref)
    hc_prefill._STATE["broken"] = False
    before = fallbacks.counts().get("qwen4_hc_prefill", {}).get("count", 0)
    module = Module()
    module.input_mix_weight_down = Module()
    module.input_mix_weight_down.weight = mx.zeros((1, 1))
    module.input_mix_weight_up = Module()
    module.input_mix_weight_up.bits = 4
    with caplog.at_level("WARNING"):
        out = hc_prefill._checked(module, ref[0], None)
    assert out is ref
    assert hc_prefill._STATE["broken"] is True
    assert fallbacks.counts()["qwen4_hc_prefill"]["count"] == before + 1
    if not before:  # ``first`` keeps the first reason of the process
        assert "differs by" in fallbacks.counts()["qwen4_hc_prefill"]["first"]
    hc_prefill._STATE["broken"] = False
    _ = engagement


def test_hc_prefill_nax_split_k_rule_is_pure_arithmetic():
    from yunshu_engine.kernels.omlx_q4 import hc_prefill_nax

    assert hc_prefill_nax.GROUP_SIZE == 64
    # a few output tiles at few rows stays on MLX's split-K kernel; MIN_ROWS is where the unsplit kernel starts for wide outputs
    assert not hc_prefill_nax.plain_qmm_nax(hc_prefill.MIN_ROWS - 1, 64)
    assert hc_prefill_nax.plain_qmm_nax(4096, 4096)
