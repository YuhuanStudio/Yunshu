"""``blocks.mlp_experts``: the expert kernels behind a SwitchGLU equal its own call bit for bit (and refuse what they cannot read).

Runs on the M3 (Metal). Every format records its stage-wise max abs difference to the module's own ops (gate, up, the
activation, down, the whole call) through ``record_property`` and prints it, so a format that is not bit-equal says where.
"""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.switch_layers import SwitchGLU

from yunshu_engine.blocks import mlp_experts as fx
from yunshu_engine.blocks.owned import base_class, is_owned

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

E, D, H = 32, 512, 512


def _switch(bits, group, seed=3, hidden=D, width=H, cls=SwitchGLU):
    mx.random.seed(seed)
    sw = cls(hidden, width, E)
    sw.set_dtype(mx.bfloat16)
    nn.quantize(sw, group_size=group, bits=bits)
    mx.eval(sw.parameters())
    return sw


def _inputs(rows, top_k, seed=5, hidden=D):
    mx.random.seed(seed)
    x = mx.random.normal((rows, 1, hidden)).astype(mx.bfloat16)
    # distinct experts per row, a few rows sharing an expert
    inds = mx.stack([mx.random.permutation(E)[:top_k] for _ in range(rows)])[
        :, None, :
    ].astype(mx.uint32)
    if rows > 1:
        inds[1] = inds[0]
    return x, inds


def _diff(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def _stage_diffs(sw, x, inds):
    """Max abs difference of each kernel stage to the module's own op over the same routes."""
    top_k = inds.shape[-1]
    xe = mx.expand_dims(x, (-2, -3))
    flat = inds.reshape(-1).astype(mx.uint32)
    xs = x.reshape(-1, x.shape[-1])
    gate = sw.gate_proj(xe, inds).reshape(flat.size, -1)
    up = sw.up_proj(xe, inds).reshape(flat.size, -1)
    act = sw.activation(sw.up_proj(xe, inds), sw.gate_proj(xe, inds)).reshape(
        flat.size, -1
    )
    want_down = sw.down_proj(
        sw.activation(sw.up_proj(xe, inds), sw.gate_proj(xe, inds)), inds
    ).reshape(flat.size, -1)
    kg, ku = fx.gateup_projections(xs, flat, sw, top_k)
    kact = fx.gateup(xs, flat, sw, top_k)
    kdown = fx.down(
        act, flat, sw.down_proj
    )  # the down kernel on the module's own activation
    return {
        "gate": _diff(kg, gate),
        "up": _diff(ku, up),
        "act": _diff(kact, act),
        "down": _diff(kdown, want_down),
    }


# routes per call stay below 64: SwitchGLU sorts from 64 on (a different kernel, the module's own call there)
CASES = [(1, 4), (3, 8), (7, 8), (16, 2)]
FORMATS = [(4, 32), (4, 64), (2, 64), (8, 64), (3, 32), (6, 64), (5, 128)]


@pytest.mark.parametrize("bits,group", FORMATS)
@pytest.mark.parametrize("rows,top_k", CASES)
def test_kernels_equal_switchglu(bits, group, rows, top_k, record_property):
    sw = _switch(bits, group)
    assert fx.rule(sw) is None
    x, inds = _inputs(rows, top_k)
    want = sw(x, inds)
    got = fx.experts_call(sw, x, inds)
    assert got.shape == want.shape and got.dtype == want.dtype
    stages = _stage_diffs(sw, x, inds)
    whole = _diff(got, want)
    for name, value in {**stages, "call": whole}.items():
        record_property(f"max_abs_diff_{name}", value)
    print(
        f"max_abs_diff bits={bits} group={group} rows={rows} top_k={top_k}: {stages} call={whole}"
    )
    assert mx.array_equal(got, want), f"max_abs_diff per stage {stages}, call {whole}"


def test_mlx_vlm_switchglu_is_the_same_reference(record_property):
    from mlx_vlm.models.switch_layers import SwitchGLU as VlmSwitchGLU

    sw = _switch(4, 64, cls=VlmSwitchGLU)
    assert fx.rule(sw) is None
    x, inds = _inputs(3, 8)
    got = fx.experts_call(sw, x, inds)
    whole = _diff(got, sw(x, inds))
    record_property("max_abs_diff_call", whole)
    assert mx.array_equal(got, sw(x, inds)), f"max_abs_diff {whole}"


def test_a_row_does_not_depend_on_its_neighbours():
    sw = _switch(4, 64)
    x, inds = _inputs(7, 8)
    alone = mx.concatenate(
        [fx.experts_call(sw, x[i : i + 1], inds[i : i + 1]) for i in range(7)]
    )
    assert mx.array_equal(fx.experts_call(sw, x, inds), alone)


@pytest.mark.parametrize("cls_name", ["lm", "vlm"])
def test_owned_switch_takes_the_kernels_and_releases(cls_name):
    from mlx_vlm.models.switch_layers import SwitchGLU as VlmSwitchGLU

    sw = _switch(4, 64, cls=SwitchGLU if cls_name == "lm" else VlmSwitchGLU)
    holder = nn.Module()
    holder.switch_mlp = sw
    want_small = sw(*_inputs(2, 4))
    found = fx.install(holder)
    assert found == {"fused_experts": 1, "refused": {}} and is_owned(sw)
    assert type(sw).__name__ == "SwitchGLU" and base_class(type(sw)) in (
        SwitchGLU,
        VlmSwitchGLU,
    )
    before = dict(fx.STATS)
    assert mx.array_equal(sw(*_inputs(2, 4)), want_small)
    assert fx.STATS["calls"] == before["calls"] + 1
    # a call of 64 routes or more keeps the module's own (sorting) gather
    big = _inputs(8, 8)
    assert mx.array_equal(sw(*big), base_class(type(sw)).__call__(sw, *big))
    assert fx.STATS["stock_routes"] == before["stock_routes"] + 1
    assert fx.install(holder)["fused_experts"] == 0  # idempotent
    assert fx.uninstall() == 1 and not is_owned(sw)


def test_vlm_combine_arguments_are_served_or_left_to_the_module():
    from mlx_vlm.models.switch_layers import SwitchGLU as VlmSwitchGLU

    sw = _switch(4, 64, cls=VlmSwitchGLU)
    holder = nn.Module()
    holder.switch_mlp = sw
    x, inds = _inputs(2, 4)
    weights = mx.random.uniform(shape=inds.shape).astype(mx.bfloat16)
    shared = mx.random.normal(x.shape).astype(mx.bfloat16)
    want = sw(x, inds, weights, shared)
    fx.install(holder)
    before = dict(fx.STATS)
    assert mx.array_equal(
        sw(x, inds, weights, shared), want
    )  # a [rows, 1, D] decode call: served, combined by the module
    assert fx.STATS["calls"] == before["calls"] + 1
    xw = mx.concatenate(
        [x, x], axis=1
    )  # a 2-token window carrying weights: mlx-vlm's own exact ops
    iw = mx.concatenate([inds, inds], axis=1)
    ww = mx.concatenate([weights, weights], axis=1)
    sh = mx.concatenate([shared, shared], axis=1)
    fx.uninstall()
    want_w = sw(xw, iw, ww, sh)
    fx.install(holder)
    before = dict(fx.STATS)
    assert mx.array_equal(sw(xw, iw, ww, sh), want_w)
    assert fx.STATS["stock_args"] == before["stock_args"] + 1
    fx.uninstall()


def _fp32_scales():
    sw = _switch(4, 64)
    sw.gate_proj.scales = sw.gate_proj.scales.astype(mx.float32)
    return sw


@pytest.mark.parametrize(
    "build,why",
    [
        (lambda: _fp32_scales(), "scale-dtype"),
        (lambda: nn.Linear(4, 4), "not-switchglu"),
    ],
)
def test_rule_refuses(build, why):
    assert fx.rule(build()) == why
