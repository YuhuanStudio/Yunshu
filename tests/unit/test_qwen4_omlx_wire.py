"""Wiring of the oMLX decode stack into Flash-Next (YUNSHU_QWEN4_OMLX_DECODE, default on).

Dispatch-selection tests with decode_hc / decode_moe / verify_moe monkeypatched (the arithmetic itself is
oMLX's and is measured on the GPU smoke, not re-derived here). The expert projections are the model's split
gate_proj / up_proj tensors, read in place: there is no restack.
"""

from __future__ import annotations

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
def test_moe_multi_row_never_takes_omlx_path(monkeypatch, flag_on, rows):
    # only one packed row takes the oMLX path (MOE_WINDOW_MAX_ROWS == 1): no decode_moe, no verify_moe
    _patch_plan(monkeypatch)
    monkeypatch.setattr(
        omlx_decode,
        "decode_moe",
        lambda block, x: pytest.fail("multi-row MoE must not call decode_moe"),
    )
    monkeypatch.setattr(
        omlx_decode,
        "verify_moe",
        lambda block, x: pytest.fail("multi-row MoE must not call verify_moe"),
    )
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts

    monkeypatch.setattr(
        experts, "router", lambda x2d, rows: (_ for _ in ()).throw(StopIteration)
    )
    with pytest.raises(StopIteration):
        tf_hc_forward._moe(_Mlp(), mx.zeros((rows, 2048), dtype=mx.bfloat16))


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


def test_nax_gather_expert_class_has_the_same_layout_and_is_accepted():
    """kernels/nax_gather.py's NaxGather subclass only overrides __call__; its arrays are the base
    class's, so the decode layout check accepts it and rejects any other subclass."""
    from yunshu_engine.kernels import nax_gather

    class QuantizedSwitchLinear(
        nn.Module
    ):  # the name nax_gather swaps (its subclass: NaxGather<name>)
        pass

    Base = QuantizedSwitchLinear
    layer = Base()
    layer.weight = mx.zeros((2, 8, 4), dtype=mx.uint32)
    layer.scales = mx.ones((2, 8, 1), dtype=mx.bfloat16)
    layer.biases = mx.zeros((2, 8, 1), dtype=mx.bfloat16)
    layer.bits, layer.group_size, layer.mode = 4, 64, "affine"
    swapped = nax_gather._swapped_class(Base)
    nax = swapped()
    for name in ("weight", "scales", "biases"):
        nax[name] = layer[name]
    nax.bits, nax.group_size, nax.mode = 4, 64, "affine"
    assert type(nax).__name__ == "NaxGatherQuantizedSwitchLinear"
    assert omlx_decode._quantized_ok(nax, Base)
    assert omlx_decode._quantized_ok(layer, Base)

    class Other(Base):
        pass

    other = Other()
    for name in ("weight", "scales", "biases"):
        other[name] = layer[name]
    other.bits, other.group_size, other.mode = 4, 64, "affine"
    assert not omlx_decode._quantized_ok(other, Base)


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


def test_router_and_shared_gate_nax_subclasses_are_plain_layouts():
    """kernels/nax_raw.py: DenseBlockLinear (router, nn.Linear subclass) and NaxRawLinear (QuantizedLinear
    subclass) override only __call__; the decode layout accepts exactly those subclasses."""
    DenseBlockLinear = type("DenseBlockLinear", (nn.Linear,), {})
    NaxRawLinear = type("NaxRawLinear", (nn.QuantizedLinear,), {})
    Impostor = type("DenseBlockLinear", (DenseBlockLinear,), {})  # wrong base: rejected
    router = DenseBlockLinear.__new__(DenseBlockLinear)
    assert omlx_decode._is_expert_class(router, nn.Linear)
    assert not omlx_decode._is_expert_class(Impostor.__new__(Impostor), nn.Linear)
    assert not omlx_decode._is_expert_class(
        nn.Linear.__new__(nn.Linear), nn.QuantizedLinear
    )
    raw = NaxRawLinear.__new__(NaxRawLinear)
    assert omlx_decode._is_expert_class(raw, nn.QuantizedLinear)


@pytest.mark.parametrize(
    ("total", "expected"),
    [(0, False), (1, True), (2, False), (6, False), (7, False), (8, False)],
)
def test_hc_rows_eligible_is_one_row_only(total, expected):
    # only one packed row takes the oMLX two-launch HC (HC_MAX_ROWS == 1); every other row count keeps ours
    assert omlx_decode.hc_rows_eligible(total) is expected


def test_segment_runs_eager_then_compiled_and_stays_eager_when_declined():
    import mlx.core as mx

    from yunshu_engine.arch.qwen4 import flashnext

    flashnext._SEGMENTS.clear()
    calls = []

    def factory():
        def body(x, y):
            calls.append(1)
            return (x + y, x * y)

        return body

    x, y = mx.array([1.0, 2.0]), mx.array([3.0, 4.0])
    for _ in range(4):
        out = flashnext._segment(("t", 1), factory, (x, y), (0, 0))
        assert out[0].tolist() == [4.0, 6.0] and out[1].tolist() == [3.0, 8.0]
    assert flashnext._SEGMENTS[("t", 1)][0] == "compiled"
    assert len(calls) <= 3  # eager once, traced once, then replayed without the body
    assert flashnext._segment(("t", 2), lambda: lambda *a: None, (x,), (0, 0)) is None
    assert flashnext._SEGMENTS[("t", 2)][0] == "eager"
    flashnext._SEGMENTS.clear()
