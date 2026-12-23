"""Wiring of the oMLX decode stack into Flash-Next (YUNSHU_QWEN4_OMLX_DECODE, default on).

Dispatch-selection tests with decode_hc / decode_moe / verify_moe monkeypatched (the arithmetic itself is
oMLX's and is measured on the GPU smoke, not re-derived here). The expert projections are the model's split
gate_proj / up_proj tensors, read in place: there is no restack.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine import settings
from yunshu_engine.arch.qwen4.kernels import omlx_decode, tf_hc_forward


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setattr(omlx_decode, "enabled", lambda: True)


class _Switch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Module()
        self.up_proj = nn.Module()


class _Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.switch_mlp = _Switch()


def _patch_plan(monkeypatch):
    plan = {"router": None, "top_k": 8, "experts": 256, "sw": None, "se": None}
    monkeypatch.setattr(tf_hc_forward, "_moe_plan", lambda mlp: plan)


def test_moe_one_token_takes_decode_moe(monkeypatch, flag_on):
    _patch_plan(monkeypatch)
    calls = []

    def fake_decode_moe(block, x):
        calls.append(tuple(x.shape))
        return mx.zeros(x.shape, dtype=mx.bfloat16)

    monkeypatch.setattr(omlx_decode, "decode_moe", fake_decode_moe)
    x2d = mx.zeros((1, 2048), dtype=mx.bfloat16)
    kind, (y,) = tf_hc_forward._moe(_Mlp(), x2d)
    assert kind == "plain"
    assert tuple(y.shape) == (1, 2048)
    assert calls == [(1, 1, 2048)]


def test_moe_decline_keeps_current_path(monkeypatch, flag_on):
    _patch_plan(monkeypatch)
    monkeypatch.setattr(omlx_decode, "decode_moe", lambda block, x: None)
    reached = []

    class _Experts:
        @staticmethod
        def router(x2d, rows):
            reached.append("router")
            raise RuntimeError("current path reached")

    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts

    monkeypatch.setattr(experts, "router", _Experts.router)
    with pytest.raises(RuntimeError, match="current path reached"):
        tf_hc_forward._moe(_Mlp(), mx.zeros((1, 2048), dtype=mx.bfloat16))
    assert reached == ["router"]


def test_moe_not_taken_when_flag_off(monkeypatch):
    _patch_plan(monkeypatch)
    monkeypatch.setattr(omlx_decode, "enabled", lambda: False)
    monkeypatch.setattr(
        omlx_decode,
        "decode_moe",
        lambda block, x: pytest.fail("decode_moe must not run with the flag off"),
    )
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts

    monkeypatch.setattr(
        experts, "router", lambda x2d, rows: (_ for _ in ()).throw(StopIteration)
    )
    with pytest.raises(StopIteration):
        tf_hc_forward._moe(_Mlp(), mx.zeros((1, 2048), dtype=mx.bfloat16))


@pytest.mark.parametrize("rows", range(2, 9))
def test_moe_multi_row_takes_the_window_kernels(monkeypatch, flag_on, rows):
    # 2..8 packed rows run the one-token arithmetic per row in the window kernels: verify_moe, never decode_moe
    _patch_plan(monkeypatch)
    monkeypatch.setattr(
        omlx_decode,
        "decode_moe",
        lambda block, x: pytest.fail("a window must not call decode_moe"),
    )
    seen = []
    monkeypatch.setattr(
        omlx_decode, "verify_moe", lambda block, x: seen.append(x.shape[0]) or x
    )
    got = tf_hc_forward._moe(_Mlp(), mx.zeros((rows, 2048), dtype=mx.bfloat16))
    assert seen == [rows]
    assert got[0] == "plain"


def test_moe_wider_than_the_window_runs_in_chunks_of_eight(monkeypatch, flag_on):
    _patch_plan(monkeypatch)
    seen = []
    monkeypatch.setattr(
        omlx_decode, "verify_moe", lambda block, x: seen.append(x.shape[0]) or x
    )
    monkeypatch.setattr(omlx_decode, "decode_moe", lambda block, x: seen.append(1) or x)
    tf_hc_forward._moe(_Mlp(), mx.zeros((9, 2048), dtype=mx.bfloat16))
    assert seen == [8, 1]


def test_flag_is_on_by_default():
    assert settings.REGISTRY["YUNSHU_QWEN4_OMLX_DECODE"].default is True


def test_decode_hc_reads_served_attribute_shape(monkeypatch):
    """The served HC module carries hc_count, hc_norm.weight and the mix weights only (no hidden_size /
    hc_lowrank attributes): hidden and lowrank come from those tensors."""
    hc, hidden, lowrank = 4, 64, 16
    module = nn.Module()
    module.hc_count = hc
    module.hc_norm = nn.Module()
    module.hc_norm.weight = mx.ones((hc * hidden,), dtype=mx.bfloat16)
    module.hc_norm.eps = 1e-6
    module.input_mix_weight_down = nn.Module()
    module.input_mix_weight_down.weight = mx.zeros(
        (lowrank, hc * hidden), dtype=mx.uint32
    )
    seen = {}

    def capture(rows, hc_, hidden_, lowrank_, bits, inject):
        seen.update(hc=hc_, hidden=hidden_, lowrank=lowrank_)
        raise RuntimeError("stop after the shape read")

    monkeypatch.setattr(omlx_decode, "_hc_blocker", lambda layer, dtype: "")
    monkeypatch.setattr(omlx_decode, "decode_hc_eligible", capture)
    up = nn.Module()
    up.bits = 8
    module.input_mix_weight_up = up
    x = mx.zeros((1, 1, hc * hidden), dtype=mx.bfloat16)
    assert omlx_decode.decode_hc(module, x) is None  # declined (counted), not raised
    assert seen == {"hc": hc, "hidden": hidden, "lowrank": lowrank}


def test_moe_blocker_names_the_failed_precondition():
    block = nn.Module()
    block.top_k = 8
    block.eval()  # mlx modules start in training mode
    switch = nn.Module()
    switch.activation = nn.Module()  # not SwiGLU
    block.switch_mlp = switch
    assert omlx_decode._build_plan(block) is None
    assert "activation" in omlx_decode._LAST_BLOCKER


def test_hc_blocker_duck_types_the_arrays_and_names_the_failure():
    dtype = mx.bfloat16
    good = nn.Module()
    good.weight = mx.zeros((4, 8), dtype=mx.uint32)
    good.scales = mx.ones((4, 1), dtype=dtype)
    good.biases = mx.zeros((4, 1), dtype=dtype)
    good.bits, good.group_size, good.mode = 4, 64, "affine"
    assert omlx_decode._hc_blocker(good, dtype) == ""

    bad = nn.Module()
    bad.weight = mx.zeros((4, 8), dtype=mx.uint32)
    bad.scales = mx.ones((4, 1), dtype=mx.float32)
    bad.biases = mx.zeros((4, 1), dtype=mx.float32)
    bad.bits, bad.group_size, bad.mode = 4, 64, "affine"
    assert "scales" in omlx_decode._hc_blocker(bad, dtype)

    two_bit = nn.Module()
    two_bit.weight = mx.zeros((4, 8), dtype=mx.uint32)
    two_bit.scales = mx.ones((4, 1), dtype=dtype)
    two_bit.biases = mx.zeros((4, 1), dtype=dtype)
    two_bit.bits, two_bit.group_size, two_bit.mode = 2, 64, "affine"
    assert "bits 2" in omlx_decode._hc_blocker(two_bit, dtype)


def test_expert_layout_check_accepts_exactly_the_class():
    """A subclass may compute differently from the bare class, so the decode layout check rejects it."""

    class Plain(nn.Linear):
        pass

    assert omlx_decode._is_expert_class(nn.Linear.__new__(nn.Linear), nn.Linear)
    assert not omlx_decode._is_expert_class(Plain.__new__(Plain), nn.Linear)
    assert not omlx_decode._is_expert_class(
        nn.Linear.__new__(nn.Linear), nn.QuantizedLinear
    )


@pytest.mark.parametrize(
    ("total", "expected"),
    [(0, False), (1, True), (2, True), (8, True), (16, True), (17, False)],
)
def test_hc_rows_eligible_up_to_sixteen(total, expected):
    # 1..16 packed rows take the oMLX two-launch HC; prefill-sized packs keep the engine's own kernels
    assert omlx_decode.hc_rows_eligible(total) is expected


def test_segment_runs_eager_then_compiled_and_stays_eager_when_declined():
    import mlx.core as mx

    from yunshu_engine import module_cache
    from yunshu_engine.arch.qwen4 import flashnext

    owner = SimpleNamespace()
    calls = []

    def factory():
        def body(x, y):
            calls.append(1)
            return (x + y, x * y)

        return body

    x, y = mx.array([1.0, 2.0]), mx.array([3.0, 4.0])
    for _ in range(4):
        out = flashnext._segment(owner, ("t", 1), factory, (x, y), (0, 0, 1))
        assert out[0].tolist() == [4.0, 6.0] and out[1].tolist() == [3.0, 8.0]
    assert module_cache.get(owner, flashnext._SEGMENTS)[("t", 1)][0] == "compiled"
    assert len(calls) <= 3  # eager once, traced once, then replayed without the body
    assert (
        flashnext._segment(owner, ("t", 2), lambda: lambda *a: None, (x,), (0, 0, 1))
        is None
    )
    assert module_cache.get(owner, flashnext._SEGMENTS)[("t", 2)][0] == "eager"
