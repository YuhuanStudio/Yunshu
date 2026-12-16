# SPDX-License-Identifier: Apache-2.0
# Upstream (derived): raullenchai/Rapid-MLX (Apache-2.0), rapid_mlx/kernels/qwen4_moe_prefill.py @ ebfc1dcc (vendor.json)
"""Counting-sort permute, fused combine and the grouped-GEMM prefill path of one Qwen4 MoE block.

Derived from raullenchai/Rapid-MLX (https://github.com/raullenchai/Rapid-MLX, Apache-2.0),
file rapid_mlx/kernels/qwen4_moe_prefill.py:

- @ ebfc1dcc ("fused permute and combine kernels for MoE prefill"): the 256-bin counting sort
  (``_count_blocks_kernel``, ``_scan_offsets_kernel``, ``_scatter_perm_kernel``) that replaces the
  double argsort, and the fused epilogue (``_combine_kernel``: post-down scatter, score weighting,
  top-k sum and the gated shared-expert add in one launch). The kernel docstring's parity claim is
  upstream's: MLX 0.32.5 bf16/fp16 weighted sums accumulate sequentially in T and Sigmoid
  evaluates 1/(1+precise::exp(abs(x))) in T; the combine mirrors both.
- @ 270ea4bf ("M5 grouped GEMM for MoE prefill experts"): the admission that runs the routed
  projections through ``qwen4_moe_grouped_gemm`` (ported with it) reading X through the
  counting-sort row map, so the permuted activation copy is skipped.

Local changes: the seam is the served block itself — ``install`` wraps
``Qwen4ExpSparseMoeBlock.__call__`` (the raw model layer loop's ``self.mlp(mixed)``), the same
place upstream wires their ``SparseMoeBlock._routed_output``. The verify chains are out of scope
by wiring (= upstream's ``target_verify`` decline): the batch-invariant forwarder's
``_feed_forward``/``_tf_model`` paths keep their canonical unsorted-gather reductions, and decode
rows and short windows (``x.shape[1] <= DECODE_BLOCK_SIZE``, the stock exact-affine geometry)
decline before any compute. Upstream's sorted-gather fallback under the counting sort, the
FP32/inkling2 variants and the environment kill switches are not copied: a decline runs the
original stock call byte for byte, so no device but the admitted M5 class changes anything.

Parity target: the stock block sorts at every admitted size (``indices.size >= 64`` is part of
the admission) and the grouped GEMM is bit-identical to the sorted ``gather_qmm`` (certified
probe; measured on the M5 Max station 2026-12-15: 8/8 exact, and the combine kernel is
bit-identical to the elementwise form 12/12), so an engaged call reproduces the stock output bit
for bit — measured at the served geometry with the real checkpoint's layer-0 weights at
s=2048/512/256 (m=16384/4096/2048), and that is what the station tests assert. **The floor is
m >= MIN_FUSED_ROUTES (2048): at m <= 768 gather_qmm's sorted kernel changes reduction strategy
and the two diverge by a few ulps** (measured 2026-12-15, real weights, two activation scales),
so a prompt's small tail segment declines (``few_routes``) and keeps the stock arithmetic. (The
forwarder's unsorted gather is a different rounding class on this device — measured, max abs 8 at
synthetic O(450) magnitudes — but no served path takes it here.)
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.arch.qwen4.kernels import qwen4_moe_grouped_gemm as grouped

logger = logging.getLogger(__name__)


@cache
def _count_blocks_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_count_blocks",
        input_names=["indices"],
        output_names=["block_counts"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x, bid=threadgroup_position_in_grid.x;
        uint n=uint(indices_shape[0]); threadgroup atomic_uint hist[E];
        if (tid<E) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=bid*1024+tid; i<min(n,(bid+1)*1024); i+=256)
            atomic_fetch_add_explicit(&hist[indices[i]], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<E) block_counts[bid*E+tid]=atomic_load_explicit(&hist[tid], memory_order_relaxed);
        """,
    )


@cache
def _scan_offsets_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_scan_offsets",
        input_names=["block_counts"],
        output_names=["block_offsets", "expert_offsets"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
        uint nb=uint(block_counts_shape[0]), total=0; threadgroup uint sums[8];
        if (tid<E) for (uint b=0; b<nb; ++b) {
            block_offsets[b*E+tid]=total; total+=block_counts[b*E+tid];
        }
        uint prefix=simd_prefix_exclusive_sum(total); if (lane==31) sums[sg]=prefix+total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg==0) {
            uint v=lane<8?sums[lane]:0, p=simd_prefix_exclusive_sum(v);
            if (lane<8) sums[lane]=p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint expert_base=prefix+sums[sg];
        if (tid<E) expert_offsets[tid]=expert_base; if (tid==E-1) expert_offsets[E]=expert_base+total;
        if (tid<E) for (uint b=0; b<nb; ++b) block_offsets[b*E+tid]+=expert_base;
        """,
    )


@cache
def _scatter_perm_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_scatter_perm",
        input_names=["indices", "block_offsets"],
        output_names=["tok_idx", "idx_sorted", "inv_order"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x, bid=threadgroup_position_in_grid.x;
        uint n=uint(indices_shape[0]); threadgroup atomic_uint cursor[E];
        if (tid<E) atomic_store_explicit(&cursor[tid], block_offsets[bid*E+tid], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint flat=bid*1024+tid; flat<min(n,(bid+1)*1024); flat+=256) {
            uint e=indices[flat], pos=atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            tok_idx[pos]=flat/K; idx_sorted[pos]=e; inv_order[flat]=pos;
        }
        """,
    )


@cache
def _combine_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_combine",
        input_names=["y_sorted", "inv_order", "scores", "shared", "glog"],
        output_names=["out"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x; size_t tok=threadgroup_position_in_grid.y;
        threadgroup uint tg_pos[K]; threadgroup float tg_w[K], tg_sg;
        if (tid<K) { tg_pos[tid]=inv_order[tok*K+tid]; tg_w[tid]=float(scores[tok*K+tid]); }
        if (tid==0) {
            T gx=glog[tok]; auto y=1/(1+metal::precise::exp(metal::abs(gx))); tg_sg=float(T((gx<0)?y:1-y));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint VECS=H/8; for (uint j=tid; j<VECS; j+=256) {
            union Pack { uint4 v; T e[8]; } acc, val, sh;
            for (uint i=0; i<8; ++i) acc.e[i]=T(0);
            for (uint k=0; k<K; ++k) {
                val.v=reinterpret_cast<device const uint4*>(y_sorted)[size_t(tg_pos[k])*VECS+j];
                for (uint i=0; i<8; ++i)
                    acc.e[i]=T(float(acc.e[i])+float(T(float(val.e[i])*tg_w[k])));
            }
            sh.v=reinterpret_cast<device const uint4*>(shared)[tok*VECS+j];
            for (uint i=0; i<8; ++i) acc.e[i]=T(float(acc.e[i])+float(T(tg_sg*float(sh.e[i]))));
            reinterpret_cast<device uint4*>(out)[tok*VECS+j]=acc.v;
        }
        """,
    )


def _counting_sort_perm(
    indices: mx.array, num_experts: int
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """The (token, sorted expert, inverse, per-expert offsets) of a counting sort: one pass of
    histograms instead of the double argsort, and the row map the grouped GEMM reads X through."""
    k, n = indices.shape[-1], indices.size
    flat = indices.flatten().astype(mx.uint32)
    nb = (n + 1023) // 1024
    spec: dict[str, Any] = dict(template=[("E", num_experts)], threadgroup=(256, 1, 1))
    spec.update(output_shapes=[(nb, num_experts)], output_dtypes=[mx.uint32])
    counts = _count_blocks_kernel()(inputs=[flat], grid=(256 * nb, 1, 1), **spec)
    spec.update(
        output_shapes=[(nb, num_experts), (num_experts + 1,)],
        output_dtypes=[mx.uint32] * 2,
    )
    offsets, expert_offsets = _scan_offsets_kernel()(
        inputs=counts, grid=(256, 1, 1), **spec
    )
    tok, idx, inv = _scatter_perm_kernel()(
        inputs=[flat, offsets],
        template=[("E", num_experts), ("K", k)],
        grid=(256 * nb, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n,)] * 3,
        output_dtypes=[mx.uint32] * 3,
    )
    return tok, idx, inv, expert_offsets


def fused_combine(
    y_sorted: mx.array,
    inv_order: mx.array,
    scores: mx.array,
    shared: mx.array,
    glog: mx.array,
) -> mx.array:
    """Scatter the sorted expert rows back, weight by the router scores, sum the top-k and add
    the gated shared expert — one launch, in the same T arithmetic as the elementwise form
    ``(y[inv] * scores).sum(-2) + mx.sigmoid(glog) * shared``."""
    b, s, h = shared.shape
    out: mx.array = _combine_kernel()(
        inputs=[y_sorted, inv_order, scores, shared, glog],
        template=[("T", shared.dtype), ("K", scores.shape[-1]), ("H", h)],
        grid=(256, b * s, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shared.shape],
        output_dtypes=[shared.dtype],
    )[0]
    return out


_DECLINES: set[str] = set()
_ENGAGED_LOGGED = False
_STATE: dict[str, Any] = {"installed": False, "original": None, "glog": None}
_DECODE_BLOCK_SIZE: int | None = None


def _note_decline(reason: str) -> None:
    if reason not in _DECLINES:
        _DECLINES.add(reason)
        logger.info("[qwen4-moe-prefill] stock MoE block path (%s)", reason)


def _decode_block_size() -> int:
    """The stock decode-block width (SwitchGLU's exact-affine branch): ``install`` resolves it from
    the pinned upstream; the fallback is the value at port time."""
    global _DECODE_BLOCK_SIZE
    if _DECODE_BLOCK_SIZE is None:
        _DECODE_BLOCK_SIZE = 8
    return _DECODE_BLOCK_SIZE


#: The measured bit-identity floor: at 256 experts with the real checkpoint's layer-0 weights and
#: the real router, the grouped GEMM equals the stock sorted gather bit for bit at m >= 1024 routes
#: and diverges by a few ulps at m <= 768 (gather_qmm's sorted kernel changes reduction strategy
#: below ~1024 rows while the grouped GEMM keeps the MPP tile order; probe 2026-12-15, two
#: activation scales, routed span and full block). 2048 is twice the last divergent shape and the
#: smallest shape verified exact at every probe, so a prompt's small tail segment (an 8k prompt's
#: 4x2048+30 leaves 30 tokens = 240 routes) stays on the stock path — it is a rounding-class
#: difference, not worth any risk, and the tail is a negligible share of the tokens.
MIN_FUSED_ROUTES = 2048


def prefill_decline_reason(block: Any, x: mx.array) -> str | None:
    """Why this MoE block cannot take the fused prefill path on this input (None when it can).

    The static half of upstream's admission (training, Metal, rank, dtypes, dims) plus the four
    rules this port adds: a short window (``x.shape[1] <= DECODE_BLOCK_SIZE`` is the stock's
    exact-affine decode-block geometry, a different kernel family), too few routes for the measured
    bit-identity floor (``MIN_FUSED_ROUTES`` — a prompt's tail segment), a streamed/arena
    ``switch_mlp`` or a missing projection layout, and the grouped GEMM admission of every routed
    projection. The hardware gate lives in the grouped admission: the fused path engages only on
    the admitted M5 class, so every other device — and every decode row, short window, tail and
    verify chain — keeps its stock arithmetic untouched."""
    if getattr(block, "training", False):
        return "training"
    if not mx.metal.is_available():
        return "no_metal"
    if x.ndim != 3 or x.shape[1] <= 1:
        return "decode_or_rank"
    if x.shape[1] <= _decode_block_size():
        return "short_window"
    k = int(getattr(block, "top_k", 0))
    experts = int(getattr(block, "num_experts", 0))
    m = x.shape[0] * x.shape[1] * k
    if x.shape[-1] % 8 != 0 or not 1 <= k <= 16 or not 1 <= experts <= 256 or m < 64:
        return "dims"
    if m < MIN_FUSED_ROUTES:
        return "few_routes"
    mlp = getattr(block, "switch_mlp", None)
    if (
        mlp is None
        or getattr(mlp, "arena", None) is not None
        or not all(
            hasattr(mlp, name)
            for name in ("up_proj", "gate_proj", "down_proj", "activation")
        )
    ):
        return "switch_layout"
    for proj in (mlp.up_proj, mlp.gate_proj, mlp.down_proj):
        reason = grouped.decline_reason(proj, x.dtype, experts, m)
        if reason is not None:
            return reason
    return None


def install() -> bool:
    """Wrap ``Qwen4ExpSparseMoeBlock.__call__`` so the served prefill spans take the fused path
    when admitted (idempotent). Every decline — and the raw model's own decode spans — falls
    through to the original stock call, byte for byte. False when mlx-vlm has no Qwen4 module."""
    if _STATE["installed"]:
        return True
    try:
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        language = qwen4_first_module("language")
        from mlx_vlm.models.linear import DECODE_BLOCK_SIZE
    except Exception:  # noqa: BLE001 - no Qwen4 module in mlx-vlm
        return False
    cls = getattr(language, "Qwen4ExpSparseMoeBlock", None) if language else None
    glog = getattr(language, "_row_invariant_quantized_projection", None)
    if cls is None or glog is None:
        return False
    global _DECODE_BLOCK_SIZE
    _DECODE_BLOCK_SIZE = int(DECODE_BLOCK_SIZE)
    _STATE["glog"] = glog
    _STATE["original"] = cls.__call__
    cls.__call__ = _fused_call
    _STATE["installed"] = True
    return True


def _fused_call(block: Any, x: mx.array) -> mx.array:
    """The patched block call: the fused path when admitted, else the original stock call."""
    reason = prefill_decline_reason(block, x)
    if reason is None:
        got = fused_prefill(block, x)
        if got is not None:
            return got
        _note_decline("gemm_declined_after_admission")
    else:
        _note_decline(reason)
    return cast(mx.array, _STATE["original"](block, x))


def fused_prefill(block: Any, x: mx.array) -> mx.array | None:
    """The stock block's arithmetic with the routed span on the grouped GEMM.

    Every non-routed piece is the stock block's own call: the same gate Linear, the same precise
    softmax, the same argpartition / take_along / normalization, the same ``shared_expert(x)``, and
    the same pre-sigmoid shared-gate projection that ``_shared_expert_scale`` applies ``mx.sigmoid``
    to (the combine kernel mirrors that sigmoid). The routed span replaces the stock's sorted-
    gather-and-unsort SwitchGLU call: at every admitted size the stock sorts (``indices.size >= 64``
    is part of the admission) and the grouped GEMM is probed bit-identical to the sorted
    ``gather_qmm``, so an engaged call reproduces the stock output when the geometry probe passes.
    None when a GEMM declines after admission or a dtype the kernel reads as T does not match."""
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    k = int(block.top_k)
    inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if getattr(block, "norm_topk_prob", True):
        scores = scores / scores.sum(axis=-1, keepdims=True)

    shared_y = block.shared_expert(x)
    glog = _STATE["glog"](block.shared_expert_gate, x)

    tok, _idx, inv, offsets = _counting_sort_perm(inds, int(block.num_experts))
    m = int(inds.size)
    mlp = block.switch_mlp
    up = grouped.moe_grouped_gemm(x, mlp.up_proj, offsets, m, tok_idx=tok)
    gate = grouped.moe_grouped_gemm(x, mlp.gate_proj, offsets, m, tok_idx=tok)
    if up is None or gate is None:
        return None
    ys = grouped.moe_grouped_gemm(mlp.activation(up, gate), mlp.down_proj, offsets, m)
    if ys is None:
        return None
    if scores.dtype != shared_y.dtype or glog.dtype != shared_y.dtype:
        return None
    global _ENGAGED_LOGGED
    engagement.count("qwen4_moe_prefill_fused")
    if not _ENGAGED_LOGGED:
        _ENGAGED_LOGGED = True
        logger.info("[qwen4-moe-prefill] fused MoE prefill engaged (m=%d routes)", m)
    return fused_combine(ys.reshape(m, 1, -1), inv, scores, shared_y, glog)
