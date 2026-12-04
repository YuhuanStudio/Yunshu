# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/inkling/language.py `_MASK_V2_SRC` / `banded_additive_mask` @ v0.8.1
"""Banded relative-position attention mask with the query-dependent sink written as its last column.

Inkling-style attention adds a per-head, per-query bias to the scores: ``rel @ proj`` over the ``rel_extent`` keys behind each query
(zero further back, -inf ahead of the query, -inf past a sliding window), and one more logit per query, the sink, that competes in the
softmax with a zero key / value. The stock path builds the dense additive mask [B, H, LQ, S], then ``mx.concatenate``s the sink column
onto it, a second copy of the largest tensor of a long prefill (24 heads x 2048 x 131K x 2 B = 12.9 GB, twice). ``banded_sink_mask`` writes
the sink into column S of the same kernel's output, so the mask exists once, [B, H, LQ, S + 1]. The values are the stock kernel's, bit for
bit; only the allocation differs.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

_SRC = r"""
    // The stock banded-mask kernel plus one column: j == S holds the query's sink logit.
    const int B  = rel_shape[0];
    const int LQ = rel_shape[1];
    const int H  = rel_shape[2];
    const int S  = kshape_shape[2];
    uint j  = thread_position_in_grid.x;   // key position [0, S], S = the sink
    uint i  = thread_position_in_grid.y;   // query position [0, LQ)
    uint bh = thread_position_in_grid.z;   // b * H + h
    if ((int)i >= LQ || (int)j > S || (int)bh >= B * H) return;
    uint b = bh / H, h = bh % H;
    T val;
    if ((int)j == S) {
        val = sinks[(size_t)bh * LQ + i];
    } else {
        int dist = ((int)i + (S - LQ)) - (int)j;     // backward distance
        if (dist < 0) {
            val = (T)(-1e30f);                                   // causal
        } else if (SLIDING > 0 && dist >= (int)SLIDING) {
            val = (T)(-1e30f);                                   // sliding-window cap
        } else if (dist < (int)REL_EXTENT) {
            float acc = 0.0f;
            const size_t rbase = (size_t)b * rel_strides[0]
                + (size_t)i * rel_strides[1] + (size_t)h * rel_strides[2];
            for (uint d = 0; d < D_REL; ++d)
                acc += (float)rel[rbase + (size_t)d * rel_strides[3]]
                     * (float)proj[(size_t)d * proj_strides[0]
                                   + (size_t)dist * proj_strides[1]];
            val = (T)acc;
        } else {
            val = (T)0;                                          // in-context, outside the band
        }
    }
    out[(((size_t)b * H + h) * LQ + i) * (S + 1) + j] = val;
"""

_kernel: Any = mx.fast.metal_kernel(
    name="yunshu_banded_sink_mask",
    input_names=["rel", "proj", "kshape", "sinks"],
    output_names=["out"],
    source=_SRC,
    ensure_row_contiguous=False,
)


def _rup(a: int, m: int) -> int:
    return ((a + m - 1) // m) * m


def banded_sink_mask(rel, proj, sinks, kshape, sliding: int, rel_extent: int):
    """``rel`` [B, LQ, H, d_rel], ``proj`` [d_rel, rel_extent], ``sinks`` [B, H, LQ] (contiguous, ``rel``'s dtype), ``kshape`` the keys
    [B, n_kv, S, D] (read for its shape only; the queries are the last LQ positions) -> additive mask [B, H, LQ, S + 1], the stock
    ``concatenate([banded_additive_mask(...), sinks[..., None]], -1)``."""
    b, lq, h, d_rel = rel.shape
    s = kshape.shape[2]
    return _kernel(
        inputs=[rel, proj, kshape, sinks],
        template=[
            ("T", rel.dtype),
            ("D_REL", d_rel),
            ("REL_EXTENT", int(rel_extent)),
            ("SLIDING", int(sliding)),
        ],
        grid=(_rup(s + 1, 8), _rup(lq, 8), b * h),
        threadgroup=(8, 8, 1),
        output_shapes=[(b, h, lq, s + 1)],
        output_dtypes=[rel.dtype],
    )[0]
