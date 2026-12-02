# Upstream (derived): Quorafind/inkling2-mlx (MIT) inkling2_mini/decode_kernels.py @ 495e4a925 (`route`, `_MOE_UP`, `_MOE_DOWN`); the NVFP4 helpers come from Blaizzy/mlx-vlm (MIT) mlx_vlm/models/masked_quantized.py @ v0.8.1
"""A sparse MoE block at decode (one token row) in four kernels instead of about fourteen.

The stock block (mlx-vlm ``SparseMoE.__call__``): router matmul, sigmoid, argpartition, take-along-axis, normalise (about six kernels), three
``gather_qmm`` for gate, up and down, the softcapped SwiGLU and the weighted combine. Here:

    1. the stock router (compiled MLX ops: matmul, sigmoid, argpartition, normalise)
    3. gate + up of the R routed experts + the softcapped SwiGLU, one simdgroup per four rows (``_UP``)
    4. down projection of each route + the weighted sum over the routes in route order (``_DOWN``)

The result is bit-equal to the stock block at one decode row (tests/unit/test_inkling2_moe_bit_equal.py): the router is the stock one, the dots are
gather_qmm's NVFP4 ``qdot``, the sigmoid / tanh / divide are MLX's own expressions (test_inkling2_activation_functions), and the route sum adds each
rounded product in route order with fp contraction off (test_inkling2_combine_order). Layers whose experts are MXFP8 (20-23) keep the stock code.
"""

from __future__ import annotations

import mlx.core as mx

_UP = r"""
    // One token, R routes. A simdgroup: 4 gate rows and the same 4 up rows of one route's expert, then the softcapped SwiGLU -> act (R, INTER).
    uint route = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    int row0 = threadgroup_position_in_grid.y * 8 + sg * 4;
    int expert = int(ids[route]);
    constexpr int P = 8;
    constexpr int BLOCK = P * 32;
    constexpr int FULL = (K / BLOCK) * BLOCK;
    constexpr int TAIL = K - FULL;
    const float gs_gate = gg[expert] / (F8E4M3_MAX * F4E2M1_MAX);
    const float gs_up = gu[expert] / (F8E4M3_MAX * F4E2M1_MAX);
    const device uint8_t* wgp = (const device uint8_t*)wg + size_t(expert) * INTER * (K / 2) + row0 * (K / 2) + lane * (P / 2);
    const device uint8_t* wup = (const device uint8_t*)wu + size_t(expert) * INTER * (K / 2) + row0 * (K / 2) + lane * (P / 2);
    const device uint8_t* sgp = sg_s + size_t(expert) * INTER * (K / 16) + row0 * (K / 16) + lane / (16 / P);
    const device uint8_t* sup = su_s + size_t(expert) * INTER * (K / 16) + row0 * (K / 16) + lane / (16 / P);
    thread float xt[P];
    thread float rg[4] = {0}, ru[4] = {0};
    for (int k = 0; k < FULL; k += BLOCK) {
        load_vector<T, float, P>(x + lane * P + k, xt);
        for (int r = 0; r < 4; ++r) {
            rg[r] += qdot<float, P, 4>(wgp + r * (K / 2), xt, dequantize_scale<float, 16>(sgp[r * (K / 16)]));
            ru[r] += qdot<float, P, 4>(wup + r * (K / 2), xt, dequantize_scale<float, 16>(sup[r * (K / 16)]));
        }
        wgp += BLOCK / 2; wup += BLOCK / 2; sgp += BLOCK / 16; sup += BLOCK / 16;
    }
    if (TAIL > 0 && int(lane) < TAIL / P) {
        load_vector<T, float, P>(x + lane * P + FULL, xt);
        for (int r = 0; r < 4; ++r) {
            rg[r] += qdot<float, P, 4>(wgp + r * (K / 2), xt, dequantize_scale<float, 16>(sgp[r * (K / 16)]));
            ru[r] += qdot<float, P, 4>(wup + r * (K / 2), xt, dequantize_scale<float, 16>(sup[r * (K / 16)]));
        }
    }
    for (int r = 0; r < 4; ++r) {
        float gsum = simd_sum(rg[r]), usum = simd_sum(ru[r]);
        if (lane == 0) {
            float gate = float(T(gsum * gs_gate)), up = float(T(usum * gs_up));
            // MLX's Sigmoid for a float32 array (mlx/backend/metal/kernels/unary_ops.h): y = 1 / (1 + precise::exp(|x|)); x < 0 ? y : 1 - y
            float sig = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate)));
            sig = gate < 0 ? sig : 1.0f - sig;
            float a = metal::precise::tanh(gate / GCAP) * GCAP * sig * metal::precise::tanh(up / UCAP) * UCAP;
            act[route * INTER + row0 + r] = T(a);
        }
    }
"""

_DOWN = r"""
    #pragma METAL fp contract(off)
    // One token: simdgroup r computes 4 output rows of route r's expert; the threadgroup then sums the R routes in route order with their weights.
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    int row0 = threadgroup_position_in_grid.y * 4;
    int expert = int(ids[sg]);
    constexpr int P = 8;
    constexpr int BLOCK = P * 32;
    constexpr int FULL = (K / BLOCK) * BLOCK;
    constexpr int TAIL = K - FULL;
    const float gscale = gd[expert] / (F8E4M3_MAX * F4E2M1_MAX);
    const device uint8_t* ws = (const device uint8_t*)wd + size_t(expert) * N * (K / 2) + row0 * (K / 2) + lane * (P / 2);
    const device uint8_t* scales = sd + size_t(expert) * N * (K / 16) + row0 * (K / 16) + lane / (16 / P);
    const device T* xr = act + sg * K;
    thread float xt[P];
    thread float res[4] = {0};
    for (int k = 0; k < FULL; k += BLOCK) {
        load_vector<T, float, P>(xr + lane * P + k, xt);
        for (int r = 0; r < 4; ++r)
            res[r] += qdot<float, P, 4>(ws + r * (K / 2), xt, dequantize_scale<float, 16>(scales[r * (K / 16)]));
        ws += BLOCK / 2; scales += BLOCK / 16;
    }
    if (TAIL > 0 && int(lane) < TAIL / P) {
        load_vector<T, float, P>(xr + lane * P + FULL, xt);
        for (int r = 0; r < 4; ++r)
            res[r] += qdot<float, P, 4>(ws + r * (K / 2), xt, dequantize_scale<float, 16>(scales[r * (K / 16)]));
    }
    threadgroup float part[R][4];
    for (int r = 0; r < 4; ++r) {
        float acc = simd_sum(res[r]);
        if (lane == 0) part[sg][r] = float(T(acc * gscale));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 4) {
        float acc = 0.0f;
        for (int k = 0; k < R; ++k) acc = acc + float(wts[k]) * part[k][lane];  // no fma: the stock combine rounds each product
        out[row0 + lane] = T(acc);
    }
"""

_kernels: dict = {}
CAPTURE: list | None = (
    None  # a research hook: when a list, every call appends its routed expert indices (the decode bench's expert-choice check)
)


def _get(gate_cap: float, up_cap: float):
    """The kernels for one pair of SwiGLU caps (they are baked into the source: a template argument cannot be a float)."""
    key = (float(gate_cap), float(up_cap))
    if key not in _kernels:
        from mlx_vlm.models.masked_quantized import _HEADER

        up_src = _UP.replace("GCAP", f"{key[0]:.9e}f").replace("UCAP", f"{key[1]:.9e}f")
        _kernels[key] = (
            mx.fast.metal_kernel(
                name="yunshu_moe_up",
                input_names=["x", "wg", "sg_s", "gg", "wu", "su_s", "gu", "ids"],
                output_names=["act"],
                header=_HEADER,
                source=up_src,
                compile_options={"math_mode": "safe"},
            ),
            mx.fast.metal_kernel(
                name="yunshu_moe_down",
                input_names=["act", "wd", "sd", "gd", "ids", "wts"],
                output_names=["out"],
                header=_HEADER,
                source=_DOWN,
                compile_options={"math_mode": "safe"},
            ),
        )
    return _kernels[key]


def supported(moe, x) -> bool:
    """One bf16 / fp16 token row through an unsharded block whose three expert projections are native NVFP4 of the layout the kernels read."""
    from mlx_vlm.models.masked_quantized import supports_masked_qmv

    sw = moe.switch_mlp
    k = x.shape[-1]
    inter = sw.gate_proj.output_dims
    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and moe.sharding_group is None
        and x.ndim == 3
        and x.shape[0] == 1
        and x.shape[1] == 1
        and x.dtype in (mx.bfloat16, mx.float16)
        and moe.gate_weight.dtype == mx.float32
        and all(
            supports_masked_qmv(p, input_alignment=8)
            for p in (sw.gate_proj, sw.up_proj, sw.down_proj)
        )
        and k % 8 == 0
        and inter % 8 == 0
        and moe.gate_weight.shape[0] <= 1024
        and moe.top_k <= 16
    )


def global_scales(moe):
    """The three projections' per-expert global scales as the kernels read them (computed once, not per call)."""
    from mlx_vlm.models.masked_quantized import _global_scale

    sw = moe.switch_mlp
    out = tuple(_global_scale(p) for p in (sw.gate_proj, sw.up_proj, sw.down_proj))
    mx.eval(*out)
    return out


def moe_decode(moe, x, gate_cap: float, up_cap: float, scales):
    """``x`` [1, 1, H] -> [1, 1, H] (x.dtype), the stock block's result bit for bit; ``scales`` from ``global_scales``."""
    r = moe.top_k
    # the stock router (compiled MLX ops): its expert order and its fp32 normalisation are the stock bits by construction
    from mlx_vlm.models.inkling2.language import _route as stock_route

    idx, wts = stock_route(
        x, moe.gate_weight, moe.e_score_correction_bias, moe.top_k, moe.route_scale
    )
    ids = idx.reshape(r).astype(mx.uint32)
    if CAPTURE is not None:
        CAPTURE.append(ids)
    act = expert_act(moe, x, ids, gate_cap, up_cap, scales)
    out = expert_down(moe, act, ids, wts, gate_cap, up_cap, scales)
    return out.reshape(x.shape)


def expert_act(moe, x, ids, gate_cap, up_cap, scales):
    """Gate + up of the routed experts and the softcapped SwiGLU: ``[R, INTER]`` in x.dtype (one kernel)."""
    gs_gate, gs_up, _ = scales
    up_k, _ = _get(gate_cap, up_cap)
    sw = moe.switch_mlp
    h = x.shape[-1]
    r = moe.top_k
    inter = sw.gate_proj.output_dims
    gp, up = sw.gate_proj, sw.up_proj
    return up_k(
        inputs=[
            x.reshape(h),
            gp.weight,
            gp.scales,
            gs_gate,
            up.weight,
            up.scales,
            gs_up,
            ids,
        ],
        template=[("T", x.dtype), ("K", h), ("INTER", inter)],
        grid=(32, inter // 8 * 2, r),
        threadgroup=(32, 2, 1),
        output_shapes=[(r, inter)],
        output_dtypes=[x.dtype],
    )[0]


def expert_down(moe, act, ids, wts, gate_cap, up_cap, scales):
    """Down projection of each route and the weighted sum over the routes: ``[H]`` in act.dtype (one kernel)."""
    _, _, gs_down = scales
    _, down_k = _get(gate_cap, up_cap)
    sw = moe.switch_mlp
    r = moe.top_k
    inter = sw.gate_proj.output_dims
    h = sw.down_proj.output_dims
    dp = sw.down_proj
    return down_k(
        inputs=[act, dp.weight, dp.scales, gs_down, ids, wts.reshape(r)],
        template=[("T", act.dtype), ("K", inter), ("N", h), ("R", r)],
        grid=(32, h // 4 * r, 1),
        threadgroup=(32, r, 1),
        output_shapes=[(h,)],
        output_dtypes=[act.dtype],
    )[0]
