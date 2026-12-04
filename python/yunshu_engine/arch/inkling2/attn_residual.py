# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/inkling2/language.py `_attention_residual` @ v0.8.1; the one-kernel decode form follows Quorafind/inkling2-mlx (`kernels.py`)
"""Block attention residual in one Metal kernel at decode (a few token rows).

``_attention_residual(states, query, normalize_values)`` over ``states`` [rows, S, W] (the finished blocks and the partial block, fp32):

    keys    = rms_norm(states)                           # eps 1e-6, no gain
    weights = softmax((keys @ query^T) * W ** -0.5, over S)   # one row of weights per query
    out     = weights @ (keys if normalize_values else states)      # [rows, NQ, W]

The stock form is a stack copy plus about eight small dependent kernels per call, 96 calls per token (20-26 us each on M5, Quorafind's trace).
One threadgroup per row does the norms, the scores, the softmax and the weighted sum; only the order of the fp32 sums differs from MLX's kernels.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

_SRC = r"""
    constexpr int NT = 256;
    threadgroup float red[8 * 64];
    threadgroup float wts[NQ * S];
    uint t = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.y;
    const device float* st = states + (size_t)row * S * W;

    float ss[S];
    for (int s = 0; s < S; ++s) ss[s] = 0.0f;
    for (uint k = t; k < (uint)W; k += NT) {
        for (int s = 0; s < S; ++s) { float v = st[s * W + k]; ss[s] += v * v; }
    }
    for (int s = 0; s < S; ++s) {
        float v = simd_sum(ss[s]);
        if (lane == 0) red[sg * S + s] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv[S];
    for (int s = 0; s < S; ++s) {
        float tot = 0.0f;
        for (int g = 0; g < 8; ++g) tot += red[g * S + s];
        inv[s] = metal::precise::rsqrt(tot / (float)W + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dt[NQ * S];
    for (int i = 0; i < NQ * S; ++i) dt[i] = 0.0f;
    for (uint k = t; k < (uint)W; k += NT) {
        for (int s = 0; s < S; ++s) {
            float key = st[s * W + k] * inv[s];
            for (int q = 0; q < NQ; ++q) dt[q * S + s] += key * query[q * W + k];
        }
    }
    for (int i = 0; i < NQ * S; ++i) {
        float v = simd_sum(dt[i]);
        if (lane == 0) red[sg * (NQ * S) + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        const float scale = metal::precise::rsqrt((float)W);
        for (int q = 0; q < NQ; ++q) {
            float sc[S];
            float mx = -INFINITY;
            for (int s = 0; s < S; ++s) {
                float tot = 0.0f;
                for (int g = 0; g < 8; ++g) tot += red[g * (NQ * S) + q * S + s];
                sc[s] = tot * scale;
                mx = metal::max(mx, sc[s]);
            }
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) { sc[s] = metal::precise::exp(sc[s] - mx); sum += sc[s]; }
            for (int s = 0; s < S; ++s) wts[q * S + s] = sc[s] / sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = t; k < (uint)W; k += NT) {
        for (int q = 0; q < NQ; ++q) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) {
                float v = st[s * W + k];
                if (NORMV) v *= inv[s];
                acc += wts[q * S + s] * v;
            }
            out[((size_t)row * NQ + q) * W + k] = acc;
        }
    }
"""

_kernel: Any = mx.fast.metal_kernel(
    name="yunshu_attn_residual",
    input_names=["states", "query"],
    output_names=["out"],
    source=_SRC,
)

MAX_ROWS = 8


def supported(states, query) -> bool:
    """fp32 [rows, S, W] states with rows <= 8, an fp32 [NQ, W] query, NQ * S <= 64."""
    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and states.ndim == 3
        and states.dtype == query.dtype == mx.float32
        and states.shape[0] <= MAX_ROWS
        and query.ndim == 2
        and states.shape[-1] == query.shape[-1]
        and query.shape[0] * states.shape[1] <= 64
    )


def attn_residual(states, query, normalize_values: bool):
    """``states`` [rows, S, W] fp32, ``query`` [NQ, W] fp32 -> [rows, NQ, W] fp32."""
    rows, s, w = states.shape
    nq = query.shape[0]
    return _kernel(
        inputs=[states, query],
        template=[("S", s), ("NQ", nq), ("W", w), ("NORMV", bool(normalize_values))],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, nq, w)],
        output_dtypes=[mx.float32],
    )[0]
