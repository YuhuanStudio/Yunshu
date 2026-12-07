"""CPU tests for the Qwen4 oMLX decode port (kernels/omlx_decode.py).

No Metal kernel runs here: the decode predicate is integer arithmetic and the plan refusals return
before any kernel is built (default device switched to CPU for the test). The split gate/up tensors
are read in place, so there is no restack to test.
"""

from __future__ import annotations

import pathlib

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine import fallbacks, settings
from yunshu_engine.arch.qwen4.kernels import omlx_decode as od


class Mod(dict):
    """Minimal stand-in for an mlx Module: dict-like, attribute access maps to keys."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        del self[key]


@pytest.fixture(autouse=True)
def _cpu_only():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    fallbacks.reset()
    try:
        yield
    finally:
        mx.set_default_device(previous)


def _expected_eligible(rows, hc, lowrank, bits, inject, gpu_class):
    """The v2 geometry written out from hc_fused._decode_v2's constraints (hidden 2560)."""
    hidden = 2560
    if gpu_class == "s":
        rps = 1 if rows == 1 else (2 if rows < 4 else 4)
        outputs = 128 if rows > 1 else 32
    else:
        rps = 1 if rows <= 2 else 2
        outputs = 32
    pack = 8 if bits == 5 else (4 if bits == 6 else 32 // bits)
    chunks = lowrank // (2 * pack)
    return (
        rows <= 16
        and hc == 4
        and lowrank % (8 * rps) == 0
        and -(-hidden // 256) <= lowrank // (8 * rps) + int(inject)
        and hidden * 2 + 32 <= 32768
        and lowrank * 2 + outputs * (chunks + 1) * 4 <= 32768
        and chunks <= 320
    )


@pytest.mark.parametrize("gpu_class", ["", "s"])
@pytest.mark.parametrize("rows", range(1, 17))
@pytest.mark.parametrize("hc", [2, 4, 8])
@pytest.mark.parametrize("lowrank", [320, 321, 640])
@pytest.mark.parametrize("bits", [4, 5, 6, 8])
@pytest.mark.parametrize("inject", [False, True])
def test_decode_hc_eligible_table(
    monkeypatch, gpu_class, rows, hc, lowrank, bits, inject
):
    monkeypatch.setattr(od, "_gpu_class", lambda: gpu_class)
    got = od.decode_hc_eligible(rows, hc, 2560, lowrank, bits, inject)
    assert got == _expected_eligible(rows, hc, lowrank, bits, inject, gpu_class)


def test_decode_hc_eligible_threadgroup_memory_bound(monkeypatch):
    # 640-wide low rank with 8-bit up weights overflows threadgroup memory on the 's' GPU class.
    monkeypatch.setattr(od, "_gpu_class", lambda: "s")
    assert not od.decode_hc_eligible(2, 4, 2560, 640, 8, False)
    assert od.decode_hc_eligible(2, 4, 2560, 320, 8, False)


def test_decode_hc_eligible_rejects_wide_rows_and_non_four_streams():
    assert od.decode_hc_eligible(16, 4, 2560, 320, 4, False)
    assert not od.decode_hc_eligible(17, 4, 2560, 320, 4, False)
    assert not od.decode_hc_eligible(1, 2, 2560, 320, 4, False)
    assert not od.decode_hc_eligible(1, 8, 2560, 320, 4, False)


def test_decode_v2_constants_match_upstream():
    assert od._V2_MAX_ROWS == 16
    assert od._V2_UP_THREADS == 320
    assert od._TG_MEMORY_BYTES == 32768
    assert od._DECODE_V2 is True


def _moe_block(top_k=8, training=False, activation=True, gate=None):
    from mlx_vlm.models.switch_layers import SwiGLU

    block = nn.Module()
    block.top_k = top_k
    switch = nn.Module()
    switch.activation = SwiGLU() if activation else nn.Module()
    switch.gate_proj = gate if gate is not None else nn.Module()
    block.switch_mlp = switch
    if not training:
        block.eval()  # mlx modules start in training mode
    return block


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"training": True}, "training"),
        ({"top_k": 9}, "top_k"),
        ({"activation": False}, "activation"),
        ({"gate": nn.Linear(4, 4)}, "gate_proj"),  # not a QuantizedSwitchLinear
    ],
)
def test_build_plan_refuses_before_any_kernel(kwargs, reason):
    assert od._build_plan(_moe_block(**kwargs)) is None
    assert reason in od._LAST_BLOCKER


def test_enabled_flag_registered_default_on():
    assert settings.REGISTRY["YUNSHU_QWEN4_OMLX_DECODE"].default is True


def test_enabled_flag_stability_is_stable():
    assert settings.REGISTRY["YUNSHU_QWEN4_OMLX_DECODE"].stability == "stable"


def test_module_reads_no_environment():
    source = pathlib.Path(od.__file__).read_text()
    assert "os.environ" not in source and "getenv" not in source


def test_decode_hc_declines_non_quantized_projections():
    # Plain Mod projections are not affine QuantizedLinear: the call declines before any launch.
    module = Mod(hc_count=4, hidden_size=8, hc_lowrank=32)
    module["input_mix_weight_down"] = Mod()
    module["input_mix_weight_up"] = Mod()
    hyper = mx.zeros((1, 1, 32), dtype=mx.bfloat16)
    assert od.decode_hc(module, hyper) is None
    assert "qwen4_omlx_hc" in fallbacks.counts()


def test_window_routing_is_topk_renormalized_and_sorted():
    import numpy as np

    rng = np.random.default_rng(0)
    logits = mx.array(rng.standard_normal((3, 32)).astype("float32")).astype(
        mx.bfloat16
    )
    picks, scores = od._window_routing(logits, 8)
    lg = np.array(logits.astype(mx.float32))
    probs = np.exp(lg - lg.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    for r in range(3):
        want = set(np.argsort(-probs[r])[:8].tolist())
        assert set(np.array(picks[r]).tolist()) == want
        assert np.isclose(
            float(np.array(scores[r].astype(mx.float32)).sum()), 1.0, atol=2e-2
        )
        order = np.array(scores[r].astype(mx.float32))
        assert all(order[i] >= order[i + 1] for i in range(len(order) - 1))


def test_verify_window_rows_outside_the_window_are_none(monkeypatch):
    # the plan builder is not reached for shapes outside 2..MOE_WINDOW_MAX_ROWS
    monkeypatch.setattr(od, "cached_per_module", lambda *a, **k: None)

    class _Block:
        top_k = 8

    for rows in (1, 2, 8, 9):
        x = mx.zeros((rows, 64), dtype=mx.bfloat16)
        assert od.verify_window_plan(_Block(), x) is None
    assert od.verify_window_plan(_Block(), mx.zeros((2, 64), dtype=mx.float32)) is None
    assert od.verify_window_plan(_Block(), mx.zeros((2, 64), dtype=mx.bfloat16)) is None
    assert od.MOE_WINDOW_MAX_ROWS == 8


def test_hc_plan_is_built_once_per_module(monkeypatch):
    """nn.Module.__setattr__ files a dict under the parameter tree, so a plan cache set by attribute never hit."""
    import mlx.nn as nn

    from yunshu_engine.arch.qwen4.kernels import omlx_decode

    calls = []
    monkeypatch.setattr(
        omlx_decode, "_build_hc_plan", lambda *a: calls.append(a) or ("plan", None)
    )
    module = nn.Module()
    for _ in range(3):
        assert omlx_decode._hc_plan(module, "bf16", 1, True) == ("plan", None)
    assert len(calls) == 1
    assert "_omlx_hc_plans" not in dict(module)  # not part of the parameter tree
    omlx_decode._hc_plan(module, "bf16", 1, False)
    assert len(calls) == 2


def test_draft_hc_calls_are_counted_apart_from_the_main_path():
    from yunshu_engine.arch.qwen4.kernels.omlx_counters import OmlxCounters

    counters = OmlxCounters()
    counters.hc(1)
    counters.hc_draft_call()
    counters.hc_draft_call()
    assert counters.hc_1row == 1
    assert "hc_draft=2" in counters.line()


def test_window_routing_ties_resolve_to_the_highest_expert_like_the_fused_router():
    import numpy as np

    logits = mx.zeros((2, 128), dtype=mx.bfloat16)  # every probability equal
    picks, scores = od._window_routing(logits, 8)
    assert np.array(picks[0]).tolist() == list(range(127, 119, -1))
    assert np.allclose(np.array(scores.astype(mx.float32)), 1 / 8, atol=1e-3)
