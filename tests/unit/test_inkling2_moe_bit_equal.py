"""The fused Inkling MoE decode block equals the stock SparseMoE bit for bit (the router is the stock one, the expert kernels reproduce
gather_qmm's NVFP4 traversal and the stock softcapped SwiGLU / route combine rounding). Stage-wise differences are printed."""

import os
from pathlib import Path

import pytest

from yunshu_verify import paths as _vpaths

mx = pytest.importorskip("mlx.core")


def _gpu() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


def _tiny_dir() -> Path | None:
    root = os.environ.get("M3_MODELS")
    path = (
        Path(root) / "tiny" / "inkling2"
        if root
        else Path(f"{_vpaths.MODELS_SECONDARY}/tiny/inkling2")
    )
    return path if (path / "config.json").exists() else None


def _twins():
    """Diagnostic twins of the module's kernels: the gate / up projections and the per-route down projections as bf16 (what gather_qmm returns)."""
    import re

    from mlx_vlm.models.masked_quantized import _HEADER

    from yunshu_engine.arch.inkling2 import moe_decode as md

    up_src = (
        re.sub(
            r"            float gate = float\(T\(gsum \* gs_gate\)\).*?act\[route \* INTER \+ row0 \+ r\] = T\(a\);\n",
            "            gate_o[route * INTER + row0 + r] = T(gsum * gs_gate);\n            up_o[route * INTER + row0 + r] = T(usum * gs_up);\n",
            md._UP,
            flags=re.S,
        )
        .replace("GCAP", "1.0f")
        .replace("UCAP", "1.0f")
    )
    down_src = re.sub(
        r"    if \(sg == 0 && lane < 4\) \{.*?\n    \}\n",
        "    if (lane < 4) parts[sg * N + row0 + lane] = T(part[sg][lane]);\n",
        md._DOWN,
        flags=re.S,
    )
    up = mx.fast.metal_kernel(
        name="yunshu_moe_up_proj",
        input_names=["x", "wg", "sg_s", "gg", "wu", "su_s", "gu", "ids"],
        output_names=["gate_o", "up_o"],
        header=_HEADER,
        source=up_src,
        compile_options={"math_mode": "safe"},
    )
    down = mx.fast.metal_kernel(
        name="yunshu_moe_down_proj",
        input_names=["act", "wd", "sd", "gd", "ids", "wts"],
        output_names=["parts"],
        header=_HEADER,
        source=down_src,
        compile_options={"math_mode": "safe"},
    )
    return up, down


def test_the_fused_moe_block_is_bit_equal_to_the_stock_block(record_property):
    path = _tiny_dir()
    if path is None:
        pytest.skip("no tiny Inkling-2 checkpoint on this machine")
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm import load
    from mlx_vlm.models.inkling2 import language as lang

    from yunshu_engine.arch.inkling2.moe_decode import global_scales, moe_decode

    model, _ = load(str(path))
    blocks = [m for _, m in model.named_modules() if isinstance(m, lang.SparseMoE)]
    mx.random.seed(5)
    xs = [(mx.random.normal((1, 1, 2304)) * 1.5).astype(mx.bfloat16) for _ in range(8)]
    total = bad = 0
    worst = 0.0
    for b in blocks:
        sw = b.switch_mlp
        scales = global_scales(b)
        b.gate_weight = b.gate_weight.astype(mx.float32)
        for x in xs:
            want = b(x)
            got = moe_decode(b, x, sw.activation.gate_cap, sw.activation.up_cap, scales)
            mx.eval(want, got)
            total += 1
            if not mx.array_equal(want, got).item():
                bad += 1
                worst = max(
                    worst,
                    float(
                        mx.abs(want.astype(mx.float32) - got.astype(mx.float32)).max()
                    ),
                )
    record_property("blocks_inputs", total)
    print(f"MOE-BITS: {total - bad}/{total} bit-equal, worst abs diff {worst}")
    assert bad == 0, (
        f"{bad}/{total} outputs differ from the stock block (worst {worst})"
    )


def test_stage_report(record_property):
    """Which stage differs: the gate + up + activation kernel, or the down + combine kernel (each fed the stock ids / weights / activation)."""
    path = _tiny_dir()
    if path is None:
        pytest.skip("no tiny Inkling-2 checkpoint on this machine")
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm import load
    from mlx_vlm.models.inkling2 import language as lang

    from yunshu_engine.arch.inkling2.moe_decode import (
        expert_act,
        expert_down,
        global_scales,
    )

    model, _ = load(str(path))
    blocks = [m for _, m in model.named_modules() if isinstance(m, lang.SparseMoE)]
    mx.random.seed(5)
    xs = [(mx.random.normal((1, 1, 2304)) * 1.5).astype(mx.bfloat16) for _ in range(8)]
    n = act_bad = down_bad = 0
    act_worst = down_worst = 0.0
    for b in blocks:
        sw = b.switch_mlp
        scales = global_scales(b)
        b.gate_weight = b.gate_weight.astype(mx.float32)
        gcap, ucap = float(sw.activation.gate_cap), float(sw.activation.up_cap)
        for x in xs:
            idx, wts = lang._route(
                x, b.gate_weight, b.e_score_correction_bias, b.top_k, b.route_scale
            )
            ids = idx.reshape(b.top_k).astype(mx.uint32)
            xe = mx.expand_dims(x, (-2, -3))
            up = sw.up_proj(xe, idx)
            gate = sw.gate_proj(xe, idx)
            act_s = sw.activation(up, gate)
            down_s = sw.down_proj(act_s, idx).squeeze(-2)
            out_s = lang._combine_routes(down_s, wts)
            act_f = expert_act(b, x, ids, gcap, ucap, scales)
            out_f = expert_down(
                b, act_s.reshape(b.top_k, -1), ids, wts, gcap, ucap, scales
            )
            mx.eval(act_s, act_f, out_s, out_f)
            n += 1
            a = act_s.reshape(b.top_k, -1)
            if not mx.array_equal(a, act_f).item():
                act_bad += 1
                act_worst = max(
                    act_worst,
                    float(
                        mx.abs(a.astype(mx.float32) - act_f.astype(mx.float32)).max()
                    ),
                )
            if not mx.array_equal(out_s.reshape(-1), out_f).item():
                down_bad += 1
                down_worst = max(
                    down_worst,
                    float(
                        mx.abs(
                            out_s.reshape(-1).astype(mx.float32)
                            - out_f.astype(mx.float32)
                        ).max()
                    ),
                )
    print(
        f"MOE-STAGES: act {n - act_bad}/{n} equal (worst {act_worst}), down+combine {n - down_bad}/{n} equal (worst {down_worst})"
    )


def test_projection_stage_report():
    """gather_qmm's gate / up bf16 outputs against the kernel's dots, (the kernels' safe math mode)."""
    path = _tiny_dir()
    if path is None:
        pytest.skip("no tiny Inkling-2 checkpoint on this machine")
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm import load
    from mlx_vlm.models.inkling2 import language as lang

    from yunshu_engine.arch.inkling2 import moe_decode as md

    model, _ = load(str(path))
    blocks = [m for _, m in model.named_modules() if isinstance(m, lang.SparseMoE)]
    mx.random.seed(5)
    xs = [(mx.random.normal((1, 1, 2304)) * 1.5).astype(mx.bfloat16) for _ in range(8)]
    for safe in (True,):  # the kernels are built in safe math mode
        kern = _twins()[0]
        n = bad = 0
        for b in blocks:
            sw = b.switch_mlp
            scales = md.global_scales(b)
            gp, up = sw.gate_proj, sw.up_proj
            for x in xs:
                idx, _ = lang._route(
                    x,
                    b.gate_weight.astype(mx.float32),
                    b.e_score_correction_bias,
                    b.top_k,
                    b.route_scale,
                )
                ids = idx.reshape(b.top_k).astype(mx.uint32)
                xe = mx.expand_dims(x, (-2, -3))
                up_s = sw.up_proj(xe, idx).reshape(b.top_k, -1)
                gate_s = sw.gate_proj(xe, idx).reshape(b.top_k, -1)
                inter = gp.output_dims
                gate_f, up_f = kern(
                    inputs=[
                        x.reshape(-1),
                        gp.weight,
                        gp.scales,
                        scales[0],
                        up.weight,
                        up.scales,
                        scales[1],
                        ids,
                    ],
                    template=[("T", x.dtype), ("K", x.shape[-1]), ("INTER", inter)],
                    grid=(32, inter // 8 * 2, b.top_k),
                    threadgroup=(32, 2, 1),
                    output_shapes=[(b.top_k, inter)] * 2,
                    output_dtypes=[x.dtype] * 2,
                )
                mx.eval(up_s, gate_s, gate_f, up_f)
                n += 1
                if not (
                    mx.array_equal(up_s, up_f).item()
                    and mx.array_equal(gate_s, gate_f).item()
                ):
                    bad += 1
        print(f"MOE-PROJ safe={safe}: gate/up dots equal {n - bad}/{n}")


def test_down_projection_stage_report():
    """gather_qmm's per-route down outputs against the kernel's per-route dots (before the weighted sum)."""
    path = _tiny_dir()
    if path is None:
        pytest.skip("no tiny Inkling-2 checkpoint on this machine")
    if not _gpu():
        pytest.skip("the kernels need the Metal GPU as default device")
    from mlx_vlm import load
    from mlx_vlm.models.inkling2 import language as lang

    from yunshu_engine.arch.inkling2 import moe_decode as md

    model, _ = load(str(path))
    blocks = [m for _, m in model.named_modules() if isinstance(m, lang.SparseMoE)]
    mx.random.seed(5)
    xs = [(mx.random.normal((1, 1, 2304)) * 1.5).astype(mx.bfloat16) for _ in range(8)]
    kern = _twins()[1]
    n = bad = 0
    for b in blocks:
        sw = b.switch_mlp
        scales = md.global_scales(b)
        dp = sw.down_proj
        h = dp.output_dims
        inter = sw.gate_proj.output_dims
        for x in xs:
            idx, wts = lang._route(
                x,
                b.gate_weight.astype(mx.float32),
                b.e_score_correction_bias,
                b.top_k,
                b.route_scale,
            )
            ids = idx.reshape(b.top_k).astype(mx.uint32)
            xe = mx.expand_dims(x, (-2, -3))
            act_s = sw.activation(sw.up_proj(xe, idx), sw.gate_proj(xe, idx))
            down_s = sw.down_proj(act_s, idx).reshape(b.top_k, h)
            parts = kern(
                inputs=[
                    act_s.reshape(b.top_k, inter),
                    dp.weight,
                    dp.scales,
                    scales[2],
                    ids,
                    wts.reshape(b.top_k),
                ],
                template=[("T", x.dtype), ("K", inter), ("N", h), ("R", b.top_k)],
                grid=(32, h // 4 * b.top_k, 1),
                threadgroup=(32, b.top_k, 1),
                output_shapes=[(b.top_k, h)],
                output_dtypes=[x.dtype],
            )[0]
            mx.eval(down_s, parts)
            n += 1
            if not mx.array_equal(down_s, parts).item():
                bad += 1
    print(f"MOE-DOWN: per-route down dots equal {n - bad}/{n}")
