# Upstream (derived): ashhart/TensorFold @ 7c22033 (Apache-2.0), zig/kernels/metal/prefill/fn_attn.metal (tf_sattn_nax) and zig/kernels/metal/nax.h; fragment helpers and the attention loop are kept, the key list is formed from the QSA block indices in the kernel and the fused output gate is dropped. See THIRD_PARTY_NOTICES.md.
"""Indexed-sparse QSA prefill attention on the M5 tensor units for Qwen3.8-Flash-Next (qwen4_exp).

Upstream's prefill (``qsa_kernel.qsa_sparse_attention``) runs one 1024-thread scalar kernel per
(query, head): every one of the 12 query heads that share a key head re-reads the same 2051 selected keys
and multiplies them on the SIMD ALUs. Here one threadgroup owns (query row, key head): the 12 heads are
one 16-row operand of the tensor-unit matmul, the selected keys are gathered once in blocks of 32 and the
softmax is an fp32 online softmax. Each row's result depends on that row alone, so the output does not
depend on how a prompt is split into chunks.

Selected keys of a row: the sorted ascending selected blocks (4 keys each) followed by the 0-3 tokens of the
incomplete tail block, the same set and order the upstream kernel visits. Short prefixes need no separate path:
every complete block is selected, so the set is every key up to the row's end.
"""

from __future__ import annotations

import logging
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.kernels import gpu_probe

_CELLS: dict[int, list[int]] = {}  # per-head-count cells, created on first use
_C_QSA_SPARSE_PREFILL_ENGAGED = engagement.cheap("qsa.sparse_prefill.engaged")
_C_QSA_SPARSE_PREFILL_FALLBACK = engagement.cheap("qsa.sparse_prefill.fallback")
_C_QSA_SPARSE_PREFILL_SEGMENTED = engagement.cheap("qsa.sparse_prefill.segmented")

logger = logging.getLogger(__name__)

D, KV, BLOCK, TOPK = 256, 2, 4, 512
# query head counts the kernel is built for (GQA = heads / KV query heads per key head); each gets its own kernel
SUPPORTED_HEADS = (16, 24)

_HEADER = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace tfp {
using namespace metal;
#define TF_UNROLL _Pragma("clang loop unroll(full)")
template <typename T>
using frag = vec<T, 8>;

// Lane l holds rows home.y and home.y + 8, columns home.x .. home.x + 3 of every fragment (the M5 operand layout).
inline short2 frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

template <typename T, typename S>
inline void frag_get_in(thread frag<T>& f, const device S* p, int ld, int r, int c, short2 home, int nr, int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    const int rr = r + home.y + (e >> 2) * 8, cc = c + home.x + (e & 3);
    f[e] = (rr < nr && cc < nc) ? T(p[rr * ld + cc]) : T(0);
  }
}

// (lo | hi) += a * (b0 | b1): one 16x32x16 multiply-accumulate on the tensor unit, relaxed precision as MLX asks.
template <bool TA, bool TB, typename C, typename A, typename B>
inline void mma_16x32(thread frag<C>& lo, thread frag<C>& hi, thread const frag<A>& a, thread const frag<B>& b0,
                      thread const frag<B>& b1) {
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, TA, TB, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<A, B, C>();
  auto right = op.template get_right_input_cooperative_tensor<A, B, C>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, C>();
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}
#define TF_COL(e) (e & 3)
}  // namespace tfp

namespace tfa {
using namespace tfp;
// A fragment row's max (MAX) or sum over the 32 columns of (f0 | f1), for the lane's rows home.y and home.y + 8.
template <bool MAX>
inline void row_fold(thread const frag<float>& f0, thread const frag<float>& f1, thread float (&r)[2]) {
  TF_UNROLL
  for (short h = 0; h < 2; h++) {
    const short b = 4 * h;
    float t0 = MAX ? max(max(f0[b], f0[b + 1]), max(f0[b + 2], f0[b + 3])) : (f0[b] + f0[b + 1]) + (f0[b + 2] + f0[b + 3]);
    float t1 = MAX ? max(max(f1[b], f1[b + 1]), max(f1[b + 2], f1[b + 3])) : (f1[b] + f1[b + 1]) + (f1[b + 2] + f1[b + 3]);
    float t = MAX ? max(t0, t1) : t0 + t1;
    const float u = simd_shuffle_xor(t, ushort(1));
    t = MAX ? max(t, u) : t + u;
    const float w = simd_shuffle_xor(t, ushort(8));
    t = MAX ? max(t, w) : t + w;
    r[h] = MAX ? max(r[h], t) : r[h] + t;
  }
}
// Key j of a row: the selected blocks (ascending, 4 keys each) then the incomplete tail block.
inline int qsa_key(const device int* bi, int j, int ncomplete, int tail_start) {
  return j < ncomplete ? bi[j >> 2] * 4 + (j & 3) : tail_start + (j - ncomplete);
}
}  // namespace tfa
"""

_SOURCE = r"""
  constexpr int D = 256, H = __HEADS__, GQA = __GQA__, BK = 32, DS = 64, NB = 512;
  constexpr float masked = -3.402823466e+38f;
  const int T = int(Q_shape[2]);
  const long KROW = long(K_strides[2]), VROW = long(V_strides[2]);   // the cache's row stride; columns are contiguous
  const int r = int(threadgroup_position_in_grid.x), g = int(threadgroup_position_in_grid.y);
  const ushort lane = thread_index_in_simdgroup;
  const ushort sg = simdgroup_index_in_threadgroup;
  const int qe = QE[r], nsel = NSEL[r];
  const int tail_start = (qe / 4) * 4;
  const int ncomplete = nsel * 4;
  const int n = ncomplete + (qe - tail_start);
  const device int* bi = BI + long(r) * NB + (NB - nsel);   // the selected blocks are the last nsel of the sorted row
  const device bfloat* Kh = K + long(g) * long(K_strides[1]) + DS * int(sg);
  const device bfloat* Vh = V + long(g) * long(V_strides[1]) + DS * int(sg);
  const tfp::short2 home = tfp::frag_home(lane);
  threadgroup float part[4][16 * BK];
  tfp::frag<bfloat> q[DS / 16];
  const device bfloat* Qr = Q + (long(GQA) * g * T + r) * D + DS * int(sg);
  TF_UNROLL
  for (short d = 0; d < DS / 16; d++) tfp::frag_get_in(q[d], Qr, T * D, 0, 16 * d, home, GQA, DS);
  tfp::frag<float> acc[DS / 16];
  TF_UNROLL
  for (short i = 0; i < DS / 16; i++) acc[i] = tfp::frag<float>(0);
  float top[2] = {masked, masked}, total[2] = {0.0f, 0.0f};
  const float scale2 = SC[0] * 1.44269504089f;
  const int blocks = (n + BK - 1) / BK;
  for (int kb = 0; kb < blocks; kb++) {
    const int j0 = kb * BK;
    int key[4];
    TF_UNROLL
    for (short i = 0; i < 4; i++) {
      const int j = j0 + 16 * (i >> 1) + home.y + 8 * (i & 1);
      key[i] = j < n ? tfa::qsa_key(bi, j, ncomplete, tail_start) : 0;
    }
    tfp::frag<float> s[2] = {tfp::frag<float>(0), tfp::frag<float>(0)};
    TF_UNROLL
    for (short d = 0; d < DS / 16; d++) {
      tfp::frag<bfloat> k0, k1;
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        const int c = 16 * d + home.x + (e & 3);
        k0[e] = KLOAD(key[(e >> 2)], c);
        k1[e] = KLOAD(key[2 + (e >> 2)], c);
      }
      tfp::mma_16x32<false, true>(s[0], s[1], q[d], k0, k1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) part[sg][(home.y + (e >> 2) * 8) * BK + 16 * f + home.x + TF_COL(e)] = s[f][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        const int at = (home.y + (e >> 2) * 8) * BK + 16 * f + home.x + TF_COL(e);
        const float v = ((part[0][at] + part[1][at]) + part[2][at]) + part[3][at];
        const int j = j0 + 16 * f + home.x + TF_COL(e);
        s[f][e] = j < n ? v * scale2 : masked;
      }
    }
    float top_new[2] = {top[0], top[1]};
    tfa::row_fold<true>(s[0], s[1], top_new);
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) s[f][e] = fast::exp2(s[f][e] - top_new[e >> 2]);
    }
    float keep[2];
    TF_UNROLL
    for (short hh = 0; hh < 2; hh++) {
      keep[hh] = fast::exp2(top[hh] - top_new[hh]);
      top[hh] = top_new[hh];
      total[hh] = total[hh] * keep[hh];
    }
    tfa::row_fold<false>(s[0], s[1], total);
    TF_UNROLL
    for (short i = 0; i < DS / 16; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) acc[i][e] = acc[i][e] * keep[e >> 2];
    }
    TF_UNROLL
    for (short d = 0; d < DS / 16; d += 2) {
      TF_UNROLL
      for (short k = 0; k < 2; k++) {
        tfp::frag<bfloat> v0, v1;
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          const int krow = key[2 * k + (e >> 2)];
          const int c = 16 * d + home.x + TF_COL(e);
          v0[e] = VLOAD(krow, c);
          v1[e] = VLOAD(krow, c + 16);
        }
        tfp::mma_16x32<false, false>(acc[d], acc[d + 1], s[k], v0, v1);
      }
    }
  }
  const float inv[2] = {1.0f / total[0], 1.0f / total[1]};
  TF_UNROLL
  for (short i = 0; i < DS / 16; i++) {
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
      const int head = home.y + (e >> 2) * 8, col = DS * int(sg) + 16 * i + home.x + TF_COL(e);
      if (head < GQA) {
        const int h = GQA * g + head;
        O[(long(h) * T + r) * D + col] = bfloat(acc[i][e] * inv[e >> 2]);
      }
    }
  }
"""

# Row loads of the one-buffer cache and of a cache in two segments (prefix rows [0, P) and a tail buffer from row P; the
# tail's own row stride and key-head stride come from K2 / V2). A row never straddles the two.
_ONE_SEG = """
  #define KLOAD(key, c) Kh[long(key) * KROW + (c)]
  #define VLOAD(key, c) Vh[long(key) * VROW + (c)]
"""
_TWO_SEG = """
  const int P = int(PFX[0]);
  const long KROW2 = long(K2_strides[2]), VROW2 = long(V2_strides[2]);
  const device bfloat* Kt = K2 + long(g) * long(K2_strides[1]) + DS * int(sg);
  const device bfloat* Vt = V2 + long(g) * long(V2_strides[1]) + DS * int(sg);
  #define KLOAD(key, c) ((key) < P ? Kh[long(key) * KROW + (c)] : Kt[long((key) - P) * KROW2 + (c)])
  #define VLOAD(key, c) ((key) < P ? Vh[long(key) * VROW + (c)] : Vt[long((key) - P) * VROW2 + (c)])
"""

_KERNELS: dict[int, Any] = {}
_READY: list[bool] = []


def kernel_source(heads: int, segments: bool = False) -> str:
    """The Metal body for ``heads`` query heads (GQA = heads / KV); only the H and GQA constants differ."""
    if heads not in SUPPORTED_HEADS:
        raise ValueError(
            f"qsa_sparse_prefill takes {SUPPORTED_HEADS} query heads, not {heads}"
        )
    body = _SOURCE.replace("__HEADS__", str(heads)).replace("__GQA__", str(heads // KV))
    # the loaders are defined right after the thread's own constants (the K / V head pointers they use)
    anchor = "  const tfp::short2 home = tfp::frag_home(lane);\n"
    return body.replace(anchor, anchor + (_TWO_SEG if segments else _ONE_SEG), 1)


def _kernel(heads: int, segments: bool = False) -> Any:
    key = heads + (1000 if segments else 0)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"qsa_sparse_prefill_nax_h{heads}" + ("_seg" if segments else ""),
            input_names=["Q", "K", "V", "BI", "NSEL", "QE", "SC"]
            + (["K2", "V2", "PFX"] if segments else []),
            output_names=["O"],
            source=kernel_source(heads, segments),
            header=_HEADER,
            ensure_row_contiguous=False,
        )
    return _KERNELS[key]


def ready() -> bool:
    """M5-class GPU (applegpu_g17 / g18): the fragment layout in the header is the M5 one."""
    if not _READY:
        _READY.append(bool(gpu_probe.caps().m5_fragments))
    return _READY[0]


def eligible(
    queries: Any, keys: Any, values: Any, block_indices: Any, block_size: int
) -> bool:
    return bool(
        isinstance(queries, mx.array)
        and queries.ndim == 4
        and queries.shape[0] == 1
        and queries.shape[1] in SUPPORTED_HEADS
        and queries.shape[2] > 2
        and queries.shape[3] == D
        and queries.dtype == mx.bfloat16
        and isinstance(keys, mx.array)
        and isinstance(values, mx.array)
        and keys.dtype == mx.bfloat16
        and values.dtype == mx.bfloat16
        and keys.shape[:2] == (1, KV)
        and keys.shape[3] == D
        and keys.shape == values.shape
        and block_indices.shape[-1] == TOPK
        and block_size == BLOCK
        and ready()
    )


def ineligible_reason(
    queries: Any, keys: Any, values: Any, block_indices: Any, block_size: int
) -> str:
    """Why ``eligible`` is False, naming the shapes (for the one-time fallback log)."""
    shape = lambda a: tuple(getattr(a, "shape", ()))  # noqa: E731
    dtype = lambda a: str(getattr(a, "dtype", "?"))  # noqa: E731
    return (
        f"queries={shape(queries)} {dtype(queries)} keys={shape(keys)} {dtype(keys)} "
        f"block_indices={shape(block_indices)} block_size={block_size}; kernel takes "
        f"queries [1,{'/'.join(map(str, SUPPORTED_HEADS))},T>2,{D}] bf16, keys [1,{KV},*,{D}] bf16, top-k {TOPK}, block {BLOCK}, "
        f"M5-class GPU (ready={ready()})"
    )


def attend(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    scale: float,
) -> mx.array:
    """Attention output ``[1, H, T, 256]`` (H in SUPPORTED_HEADS) over each row's selected blocks and tail block."""
    rows = int(queries.shape[2])
    bi = mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1))
    nsel = mx.sum((bi >= 0).astype(mx.int32), axis=-1)
    qe = mx.contiguous(query_ends.astype(mx.int32))
    out = _kernel(int(queries.shape[1]))(
        inputs=[
            mx.contiguous(queries),
            keys,
            values,
            bi.reshape(rows, TOPK),
            nsel.reshape(rows),
            qe.reshape(rows),
            mx.array([scale], dtype=mx.float32),
        ],
        grid=(rows * 128, KV, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )
    return cast("mx.array", out[0])


def eligible_segments(
    queries: Any, keys: Any, values: Any, block_indices: Any, block_size: int
) -> bool:
    """``eligible`` for K / V held as a prefix and a tail (``qsa_index_capacity.SegmentedKV``)."""
    return bool(
        hasattr(keys, "prefix")
        and hasattr(values, "prefix")
        and keys.tail.shape[2] > 0
        and eligible(queries, keys.prefix, values.prefix, block_indices, block_size)
        and eligible(queries, keys.tail, values.tail, block_indices, block_size)
    )


def attend_segments(
    queries: mx.array,
    keys: Any,
    values: Any,
    block_indices: mx.array,
    query_ends: mx.array,
    scale: float,
) -> mx.array:
    """``attend`` over K / V in two segments: a key row below the prefix length is read from the prefix, the others
    from the tail, so no contiguous copy of the cache is built (SPEC-32 step d).

    Idea after mlx-serve's ``gatherQsa256TwoSeg`` (qsa two-segment gather); the kernel is this file's, with the
    loads switched by the prefix row count."""
    rows = int(queries.shape[2])
    bi = mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1))
    nsel = mx.sum((bi >= 0).astype(mx.int32), axis=-1)
    qe = mx.contiguous(query_ends.astype(mx.int32))
    _C_QSA_SPARSE_PREFILL_SEGMENTED[0] += 1
    out = _kernel(int(queries.shape[1]), True)(
        inputs=[
            mx.contiguous(queries),
            keys.prefix,
            values.prefix,
            bi.reshape(rows, TOPK),
            nsel.reshape(rows),
            qe.reshape(rows),
            mx.array([scale], dtype=mx.float32),
            keys.tail,
            values.tail,
            mx.array([int(keys.prefix.shape[2])], dtype=mx.int32),
        ],
        grid=(rows * 128, KV, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )
    return cast("mx.array", out[0])


def install() -> bool:
    """Route eligible prefill calls of ``dispatch_qsa_attention`` to the tensor-unit kernel once."""
    try:
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        lang = qwen4_first_module("language")
    except ImportError:
        return False
    if lang is None:
        return False
    if getattr(lang.dispatch_qsa_attention, "_yunshu_sparse_prefill", False):
        return True
    original = lang.dispatch_qsa_attention

    def dispatch(queries, keys, values, block_indices, query_ends, **kw):
        if (
            kw.get("causal")
            and not kw.get("allow_sparse_decode")
            and eligible(queries, keys, values, block_indices, kw["block_size"])
        ):
            if not _C_QSA_SPARSE_PREFILL_ENGAGED[0]:
                logger.info(
                    "QSA sparse prefill attention engaged (tensor-unit kernel, %d query rows)",
                    queries.shape[2],
                )
            _C_QSA_SPARSE_PREFILL_ENGAGED[0] += 1
            heads = int(queries.shape[1])
            head_cell = _CELLS.get(heads)
            if head_cell is None:
                head_cell = _CELLS[heads] = engagement.cheap(
                    f"qsa.sparse_prefill.engaged_h{heads}"
                )
            head_cell[0] += 1
            return attend(
                queries, keys, values, block_indices, query_ends, float(kw["scale"])
            )
        if (
            kw.get("causal")
            and not kw.get("allow_sparse_decode")
            and queries.shape[2] > 2
        ):
            _C_QSA_SPARSE_PREFILL_FALLBACK[0] += (
                1  # a prefill-shaped call that kept upstream's kernel
            )
            from yunshu_engine import fallbacks

            fallbacks.record(
                "qsa_sparse_prefill",
                ineligible_reason(
                    queries, keys, values, block_indices, kw["block_size"]
                ),
            )
        return original(queries, keys, values, block_indices, query_ends, **kw)

    dispatch._yunshu_sparse_prefill = True  # type: ignore[attr-defined]
    dispatch._yunshu_inner = original  # type: ignore[attr-defined]
    # ModuleType's stub does not declare this attribute; a module's attribute store is its __dict__
    lang.__dict__["dispatch_qsa_attention"] = dispatch
    return True
