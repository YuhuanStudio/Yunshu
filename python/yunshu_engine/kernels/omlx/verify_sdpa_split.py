# SPDX-License-Identifier: Apache-2.0
#
# The tensor-op verify attention (``_gqa_causal_sdpa``) adapts the tile design
# of Splash's runtime/metal/kernels/common/paged_attention_tile.h
# (Apache-2.0, https://github.com/incoai/splash).
"""Collapse Qwen3.5/3.6 verify-width attention into causal vector-kernel calls.

mlx-vlm's ``Qwen3_5Attention`` serves a target-verify forward (q_len =
1 + draft depth) on a batch-1 dense cache with a per-row fallback: L
single-row SDPA calls over per-row K/V slices, concatenated. That costs L
dispatches plus 2L slice ops and a concat per attention layer per verify
cycle, and it is the reason deeper MTP chains stop paying on this family.

MLX's SDPA vector kernel serves causal blocks up to ``q_len * gqa <= 32``
(rows <= 5 on the dense 24/4 layout, <= 4 on the 16/2 MoE one), with
bottom-right alignment — exactly the per-row causal windows the loop
reproduces by hand. So a verify block of L rows needs only ceil(L / limit)
dispatches: rows are chunked at the vector-kernel row limit, each chunk c
covering rows [c0, c1) against ``keys[: kv_len - (L - c1)]`` with
``mask="causal"``. (Same construction as mlx-serve's ``splitCausalSdpa``,
measured +4..9% decode there with speculation on.)

The seam is ``_qwen3_5_left_padded_attention``: it runs FIRST in the
target-verify branch and its non-None result skips the row loop, while a
None keeps every existing path unchanged. This patch wraps it to claim the
batch-1 / dense-cache / head_dim-256 shape and delegate everything else
(left-padded batches, quantized caches) to the original.

Blocks of up to eight rows use ``_gqa_causal_sdpa`` where Metal 4 tensor
ops are available: one threadgroup per KV head and key split holds the rows
of all its query heads, so each key block is read once per group. Otherwise
blocks of four to eight rows use ``_wide_causal_sdpa``: one threadgroup per
query head and key split holds all rows with simdgroup matrices. Both merge
the splits in a second launch, and probabilities enter the value product in
bf16.
"""

from __future__ import annotations

import functools
import logging
import struct

import mlx.core as mx

from yunshu_engine.kernels import gpu_probe, install_registry, scope, select
from yunshu_engine.kernels.omlx.verify_qmm import is_row_exact_armed
from yunshu_engine.kernels.patching import PatchSet

logger = logging.getLogger(__name__)

_PATCHED = False
_PATCHES = PatchSet()
_ENGAGED_LOGGED: set[int] = set()
# Set per loaded model: Flash-Next / Qwen4 verify reaches this seam through mlx-vlm's batch-invariant
# verifier for its dense (pre-QSA) positions, and only the row-exact plan equals its serial decode.
_MODEL_ROW_EXACT = False


def set_model_row_exact(flag: bool, family: str | None = None) -> None:
    """Every verify call of the loaded model uses the row-exact attention (spec on == off). With ``family`` the flag is that
    family's own (kernels/scope.py makes it live while that family runs), not the last loaded model's."""
    global _MODEL_ROW_EXACT
    _MODEL_ROW_EXACT = bool(flag)
    if family is not None:
        scope.set_state(family, row_exact=bool(flag))


def _set_row_exact(value: bool) -> None:
    global _MODEL_ROW_EXACT
    _MODEL_ROW_EXACT = bool(value)


scope.bind("row_exact", lambda: _MODEL_ROW_EXACT, _set_row_exact)


# MLX fast::ScaledDotProductAttention routes to the vector kernel only while
# q_len * gqa_factor <= 32; wider blocks fall to the composed unfused path.
_VECTOR_ROW_BUDGET = 32


def _log_engaged(q_len: int) -> None:
    # One log per width; a single one-shot log would only witness the first
    # width and hide whether deeper chains route.
    if q_len not in _ENGAGED_LOGGED:
        _ENGAGED_LOGGED.add(q_len)
        logger.info(
            "[verify-split] hd-256 causal vector attention engaged (q_len=%d)",
            q_len,
        )


def _chunked_causal_sdpa(queries, keys, values, scale, limit: int):
    q_len = queries.shape[-2]
    kv_len = keys.shape[-2]
    outs = []
    c0 = 0
    while c0 < q_len:
        c1 = min(c0 + limit, q_len)
        kv_end = kv_len - (q_len - c1)
        outs.append(
            mx.fast.scaled_dot_product_attention(
                queries[..., c0:c1, :],
                keys[..., :kv_end, :],
                values[..., :kv_end, :],
                scale=scale,
                mask="causal",
            )
        )
        c0 = c1
    if len(outs) == 1:
        return outs[0]
    return mx.concatenate(outs, axis=-2)


@functools.cache
def _gpu_class() -> str:
    try:
        return gpu_probe.caps().suffix[-1:]
    except Exception:
        return ""


def _vector_plan(key_len: int, gqa_factor: int, rows: int) -> tuple:
    """MLX 0.32.2's vector-SDPA kernel plan for ``rows`` query rows over
    ``key_len`` keys (head dim 256): one pass, or two passes with this many
    key partitions. A row's arithmetic depends on the plan, not on the rows
    sharing the call."""
    devc = _gpu_class()
    if not (
        (devc in ("d", "s") and key_len >= 1024) or (gqa_factor > 1 and key_len >= 4096)
    ):
        return (1,)
    n_simds = gqa_factor * rows
    if devc == "s":
        blocks = 64
        if key_len > 1024 and n_simds > 4:
            if key_len <= 8192:
                blocks = 128
            elif key_len <= 32768:
                blocks = 256
            elif key_len <= 65536:
                blocks = 512
            else:
                blocks = 1024
    elif devc == "d":
        blocks = 128
        if n_simds <= 2 and key_len > 8192:
            blocks = 256
        elif n_simds >= 6:
            if 16384 <= key_len < 65536:
                blocks = 512
            elif key_len >= 65536:
                blocks = 1024
    else:
        blocks = 64 if n_simds >= 4 else 32
    return (2, blocks)


def _row_exact_causal_sdpa(queries, keys, values, scale, limit: int):
    """``_chunked_causal_sdpa`` whose chunks keep every row on the kernel plan
    of its own one-row decode call.

    A chunk runs MLX's plan for its last row's key count, while its earlier
    rows decode serially over fewer keys; where that crosses a plan boundary
    (one to two passes at 1024 keys, 128 to 512 partitions at 16384 on M5)
    the chunk shrinks, down to the row alone.
    """
    q_len = queries.shape[-2]
    kv_len = keys.shape[-2]
    gqa_factor = queries.shape[-3] // keys.shape[-3]
    outs = []
    c0 = 0
    while c0 < q_len:
        c1 = min(c0 + limit, q_len)
        while c1 - c0 > 1:
            kv_end = kv_len - (q_len - c1)
            plan = _vector_plan(kv_end, gqa_factor, c1 - c0)
            if all(
                _vector_plan(kv_end - offset, gqa_factor, 1) == plan
                for offset in range(c1 - c0)
            ):
                break
            c1 -= 1
        kv_end = kv_len - (q_len - c1)
        outs.append(
            mx.fast.scaled_dot_product_attention(
                queries[..., c0:c1, :],
                keys[..., :kv_end, :],
                values[..., :kv_end, :],
                scale=scale,
                mask="causal",
            )
        )
        c0 = c1
    if len(outs) == 1:
        return outs[0]
    return mx.concatenate(outs, axis=-2)


# Verify blocks wider than the vector kernel's row budget: one threadgroup per
# query head and key split holds all eight rows. Its four simdgroups each own
# 64 head dims, so partial scores meet in threadgroup memory once per 32-key
# block; a second kernel merges the splits.
_WIDE_PARTIAL = """
    constexpr int D = 256;
    constexpr int BK = 32;
    constexpr int SS = 36;   // padded partial-S row stride (floats)
    constexpr int PS = 40;   // padded P row stride (bf16)
    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    // Heads vary fastest so the query heads of one KV head read a split together.
    int qh = int(threadgroup_position_in_grid.x);
    int split = int(threadgroup_position_in_grid.y);
    int h = qh / G;
    int T = int(params[0]);
    int L = int(params[1]);
    int chunk = int(params[2]);
    float scale = as_type<float>(params[4]);
    int t_begin = split * chunk;
    int t_end = min(t_begin + chunk, T);

    threadgroup float Sp[4 * 8 * SS];
    threadgroup T_ P[8 * PS];
    threadgroup float st_m[8];
    threadgroup float st_l[8];
    threadgroup float st_a[8];

    // This simdgroup's 64-dim slice of the eight query rows, kept in registers.
    const device T_* qp = q + qh * 8 * D + int(sg) * 64;
    simdgroup_matrix<T_, 8, 8> qa[8];
    for (int dk = 0; dk < 8; ++dk)
        simdgroup_load(qa[dk], qp + dk * 8, D);
    const device T_* kh = k + h * k_strides[1] + int(sg) * 64;
    const device T_* vh = v + h * v_strides[1] + int(sg) * 64;
    int kst = int(k_strides[2]);
    int vst = int(v_strides[2]);

    simdgroup_matrix<float, 8, 8> o[8];
    for (int j = 0; j < 8; ++j) o[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    if (tid < 8) {
        st_m[tid] = -INFINITY;
        st_l[tid] = 0.0f;
    }
    short qid = short(lane / 4);
    short fm = (qid & 4) + short((lane / 2) % 4);

    for (int t0 = t_begin; t0 < t_end; t0 += BK) {
        // Partial scores over this simdgroup's dims for four 8-key tiles.
        for (int c = 0; c < 4; ++c) {
            int ts = min(t0 + c * 8, T - 8);
            simdgroup_matrix<float, 8, 8> s = simdgroup_matrix<float, 8, 8>(0.0f);
            for (int dk = 0; dk < 8; ++dk) {
                simdgroup_matrix<T_, 8, 8> kb;
                simdgroup_load(kb, kh + ts * kst + dk * 8, kst, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qa[dk], kb, s);
            }
            simdgroup_store(s, Sp + int(sg) * 8 * SS + c * 8, SS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax: 16 threads per row, two columns each.
        {
            int r = int(tid) / 16;
            int cp = (int(tid) % 16) * 2;
            float sv[2];
            float rmax = -INFINITY;
            for (int e = 0; e < 2; ++e) {
                int col = cp + e;
                int c = col / 8;
                int base = t0 + c * 8;
                int key = min(base, T - 8) + (col - c * 8);
                bool ok = r < L && key >= base && key < t_end && key <= T - L + r;
                float val = Sp[r * SS + col] + Sp[8 * SS + r * SS + col]
                    + Sp[16 * SS + r * SS + col] + Sp[24 * SS + r * SS + col];
                sv[e] = ok ? val * scale : -INFINITY;
                rmax = max(rmax, sv[e]);
            }
            for (int off = 1; off < 16; off <<= 1)
                rmax = max(rmax, simd_shuffle_xor(rmax, ushort(off)));
            float m_old = st_m[r];
            float m_new = max(m_old, rmax);
            float rsum = 0.0f;
            for (int e = 0; e < 2; ++e) {
                float p = m_new == -INFINITY ? 0.0f : exp(sv[e] - m_new);
                rsum += p;
                P[r * PS + cp + e] = T_(p);
            }
            for (int off = 1; off < 16; off <<= 1)
                rsum += simd_shuffle_xor(rsum, ushort(off));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid % 16) == 0) {
                float alpha = m_new == -INFINITY ? 1.0f : exp(m_old - m_new);
                st_a[r] = alpha;
                st_l[r] = st_l[r] * alpha + rsum;
                st_m[r] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = st_a[fm];
        for (int j = 0; j < 8; ++j) {
            o[j].thread_elements()[0] *= alpha;
            o[j].thread_elements()[1] *= alpha;
        }
        for (int kt = 0; kt < 4; ++kt) {
            simdgroup_matrix<T_, 8, 8> pa;
            simdgroup_load(pa, P + kt * 8, PS);
            int ts = min(t0 + kt * 8, T - 8);
            // Issue the tile's value loads before the products that use them.
            simdgroup_matrix<T_, 8, 8> vb[8];
            for (int j = 0; j < 8; ++j)
                simdgroup_load(vb[j], vh + ts * vst + j * 8, vst);
            for (int j = 0; j < 8; ++j)
                simdgroup_multiply_accumulate(o[j], pa, vb[j], o[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* ob = o_part + ((split * H + qh) * 8) * D + int(sg) * 64;
    for (int j = 0; j < 8; ++j)
        simdgroup_store(o[j], ob + j * 8, D);
    if (tid < 8) {
        ml_part[((split * H + qh) * 8 + int(tid)) * 2] = st_m[tid];
        ml_part[((split * H + qh) * 8 + int(tid)) * 2 + 1] = st_l[tid];
    }
"""

_WIDE_COMBINE = """
    constexpr int D = 256;
    uint d = thread_position_in_threadgroup.x;
    int r = int(threadgroup_position_in_grid.x);
    int qh = int(threadgroup_position_in_grid.y);
    int L = int(params[1]);
    int n_splits = int(params[3]);
    float M = -INFINITY;
    for (int s = 0; s < n_splits; ++s)
        M = max(M, ml_part[((s * H + qh) * 8 + r) * 2]);
    float total = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        int idx = (s * H + qh) * 8 + r;
        float m = ml_part[idx * 2];
        if (m == -INFINITY) continue;
        float w = exp(m - M);
        total += w * ml_part[idx * 2 + 1];
        acc += w * o_part[idx * D + d];
    }
    out[(qh * L + r) * D + d] = T_(acc / total);
"""

_WIDE_KERNELS: dict = {}
_WIDE_MAX_ROWS = 8
_WIDE_MIN_ROWS = 4


def _wide_kernels():
    if not _WIDE_KERNELS:
        _WIDE_KERNELS["partial"] = mx.fast.metal_kernel(
            name="omlx_verify_attn_wide_partial",
            input_names=["q", "k", "v", "params"],
            output_names=["o_part", "ml_part"],
            source=_WIDE_PARTIAL,
            # Keys and values are strided cache views; the kernel reads their
            # strides instead of copying them.
            ensure_row_contiguous=False,
        )
        _WIDE_KERNELS["combine"] = mx.fast.metal_kernel(
            name="omlx_verify_attn_wide_combine",
            input_names=["o_part", "ml_part", "params"],
            output_names=["out"],
            source=_WIDE_COMBINE,
        )
    return _WIDE_KERNELS


def _wide_causal_sdpa(queries, keys, values, scale):
    """Causal verify attention for up to eight rows at head_dim 256."""
    _, heads, q_len, dim = queries.shape
    kv_heads, kv_len = keys.shape[1], keys.shape[2]
    rows = queries[0]
    if q_len < _WIDE_MAX_ROWS:
        pad = mx.zeros((heads, _WIDE_MAX_ROWS - q_len, dim), dtype=queries.dtype)
        rows = mx.concatenate([rows, pad], axis=1)
    rows = mx.contiguous(rows)
    # About sixteen key splits per head, measured best on M3 Ultra up to 32k
    # keys. Longer caches miss the system cache, where short splits keep the
    # query heads of a KV head on the same keys (-20% at 64k).
    chunk = min(2048, max(512, (-(-kv_len // 16) + 31) // 32 * 32))
    if kv_len > 32768:
        chunk = 512
    n_splits = -(-kv_len // chunk)
    scale_bits = struct.unpack("<I", struct.pack("<f", float(scale)))[0]
    params = mx.array([kv_len, q_len, chunk, n_splits, scale_bits], dtype=mx.uint32)
    kernels = _wide_kernels()
    template = [("T_", queries.dtype), ("G", heads // kv_heads), ("H", heads)]
    o_part, ml_part = kernels["partial"](
        inputs=[rows, keys, values, params],
        template=template,
        grid=(heads * 128, n_splits, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (n_splits, heads, _WIDE_MAX_ROWS, dim),
            (n_splits, heads, _WIDE_MAX_ROWS, 2),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    (out,) = kernels["combine"](
        inputs=[o_part, ml_part, params],
        template=template,
        grid=(q_len * 256, heads, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, heads, q_len, dim)],
        output_dtypes=[queries.dtype],
    )
    return out


# Verify blocks through Metal 4 tensor ops: one threadgroup per KV head and
# key split holds the rows of every query head in its group (M = 8 x G), so
# each 64-key block is read once for the whole group.
_GQA_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_GQA_PARTIAL = """
    constexpr int D = 256;
    constexpr int N = 64;
    constexpr int KPL = N / 4;
    constexpr int M = 8 * G;
    uint tid = thread_position_in_threadgroup.x;
    int h = int(threadgroup_position_in_grid.x);
    int split = int(threadgroup_position_in_grid.y);
    int T = int(params[0]);
    int L = int(params[1]);
    int chunk = int(params[2]);
    float scale = as_type<float>(params[4]);
    int t_begin = split * chunk;
    int t_end = min(t_begin + chunk, T);

    threadgroup float scores[M * N];
    threadgroup T_ probs[M * N];
    threadgroup float row_max[M];
    threadgroup float row_sum[M];
    threadgroup float row_scale[M];
    if (tid < uint(M)) {
        row_max[tid] = -INFINITY;
        row_sum[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto qt = tensor(
        const_cast<device T_*>(q) + h * M * D,
        dextents<int, 2>{D, M},
        array<int, 2>{1, D});
    auto st = tensor((threadgroup float*)scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto pt = tensor((threadgroup T_*)probs, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto q0 = qt.template slice<D, M>(0, 0);
    auto p0 = pt.template slice<N, M>(0, 0);
    int kst = int(k_strides[2]);
    int vst = int(v_strides[2]);
    device T_* kh = const_cast<device T_*>(k) + h * k_strides[1];
    device T_* vh = const_cast<device T_*>(v) + h * v_strides[1];
    constexpr auto qk_desc = matmul2d_descriptor(
        M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<8>> qk;
    matmul2d<pv_desc, execution_simdgroups<8>> pv;
    auto v_first = tensor(vh, dextents<int, 2>{D, N}, array<int, 2>{1, vst}).template slice<D, N>(0, 0);
    auto running = pv.template get_destination_cooperative_tensor<
        decltype(p0), decltype(v_first), float>();
    for (ushort i = 0; i < running.get_capacity(); ++i)
        if (running.is_valid_element(i))
            running[i] = 0.0f;

    // Fused row f is query row f / G of query head h * G + f % G; four
    // threads own a row, KPL keys each.
    int f = int(tid) / 4;
    int col = (int(tid) % 4) * KPL;
    for (int t0 = t_begin; t0 < t_end; t0 += N) {
        int ts = min(t0, T - N);
        auto ks = tensor(kh + ts * kst, dextents<int, 2>{D, N}, array<int, 2>{1, kst})
            .template slice<D, N>(0, 0);
        auto vs = tensor(vh + ts * vst, dextents<int, 2>{D, N}, array<int, 2>{1, vst})
            .template slice<D, N>(0, 0);
        auto sc = qk.template get_destination_cooperative_tensor<
            decltype(q0), decltype(ks), float>();
        qk.run(q0, ks, sc);
        sc.store(st.template slice<N, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (f < M) {
            int r = f / G;
            float sv[KPL];
            float lmax = -INFINITY;
            for (int j = 0; j < KPL; ++j) {
                int key = ts + col + j;
                bool ok = r < L && key >= t0 && key < t_end && key <= T - L + r;
                sv[j] = ok ? scores[f * N + col + j] * scale : -INFINITY;
                lmax = max(lmax, sv[j]);
            }
            lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1)));
            lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2)));
            float pmax = row_max[f];
            float nmax = max(pmax, lmax);
            float lsum = 0.0f;
            for (int j = 0; j < KPL; ++j) {
                float p = nmax == -INFINITY ? 0.0f : exp(sv[j] - nmax);
                lsum += p;
                probs[f * N + col + j] = T_(p);
            }
            lsum += simd_shuffle_xor(lsum, ushort(1));
            lsum += simd_shuffle_xor(lsum, ushort(2));
            if (col == 0) {
                float a = (nmax == -INFINITY || nmax == pmax) ? 1.0f : exp(pmax - nmax);
                row_scale[f] = a;
                row_sum[f] = row_sum[f] * a + lsum;
                row_max[f] = nmax;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i))
                continue;
            auto c = running.get_multidimensional_index(i);
            running[i] *= row_scale[c[1]];
        }
        pv.run(p0, vs, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto target = tensor(
        o_part + (split * KVH + h) * M * D,
        dextents<int, 2>{D, M},
        array<int, 2>{1, D});
    running.store(target.template slice<D, M>(0, 0));
    if (tid < uint(M)) {
        ml_part[((split * KVH + h) * M + int(tid)) * 2] = row_max[tid];
        ml_part[((split * KVH + h) * M + int(tid)) * 2 + 1] = row_sum[tid];
    }
"""

_GQA_COMBINE = """
    constexpr int D = 256;
    constexpr int M = 8 * G;
    uint d = thread_position_in_threadgroup.x;
    int f = int(threadgroup_position_in_grid.y);
    int h = int(threadgroup_position_in_grid.z);
    int L = int(params[1]);
    int n = int(params[3]);
    int r = f / G;
    if (r >= L)
        return;
    float Mx = -INFINITY;
    for (int s = 0; s < n; ++s)
        Mx = max(Mx, ml_part[((s * KVH + h) * M + f) * 2]);
    float total = 0.0f, acc = 0.0f;
    for (int s = 0; s < n; ++s) {
        int idx = (s * KVH + h) * M + f;
        float m = ml_part[idx * 2];
        if (m == -INFINITY)
            continue;
        float w = exp(m - Mx);
        total += w * ml_part[idx * 2 + 1];
        acc += w * o_part[idx * D + d];
    }
    out[((h * G + f % G) * L + r) * D + d] = T_(acc / total);
"""

_GQA_KERNELS: dict = {}
_GQA_MAX_GROUP = 8
_GQA_MIN_KEYS = 64


def _gqa_causal_sdpa(queries, keys, values, scale):
    """Causal verify attention for up to eight rows, one pass per KV head."""
    _, heads, q_len, dim = queries.shape
    kv_heads, kv_len = keys.shape[1], keys.shape[2]
    group = heads // kv_heads
    rows = queries[0]
    if q_len < _WIDE_MAX_ROWS:
        pad = mx.zeros((heads, _WIDE_MAX_ROWS - q_len, dim), dtype=queries.dtype)
        rows = mx.concatenate([rows, pad], axis=1)
    # Rows of one KV head's query heads, [KV head][row][head in group][dim].
    fused = mx.contiguous(
        rows.reshape(kv_heads, group, _WIDE_MAX_ROWS, dim).transpose(0, 2, 1, 3)
    )
    # Short splits beyond 16k keys keep a KV head's blocks in cache between
    # splits; measured best on M3 Ultra from 2k to 64k keys.
    if kv_len > 16384:
        chunk = 512
    else:
        chunk = max(256, (-(-kv_len // 16) + 63) // 64 * 64)
    n_splits = -(-kv_len // chunk)
    scale_bits = struct.unpack("<I", struct.pack("<f", float(scale)))[0]
    params = mx.array([kv_len, q_len, chunk, n_splits, scale_bits], dtype=mx.uint32)
    if not _GQA_KERNELS:
        _GQA_KERNELS["partial"] = mx.fast.metal_kernel(
            name="omlx_verify_attn_gqa_partial",
            input_names=["q", "k", "v", "params"],
            output_names=["o_part", "ml_part"],
            source=_GQA_PARTIAL,
            header=_GQA_HEADER,
            ensure_row_contiguous=False,
        )
        _GQA_KERNELS["combine"] = mx.fast.metal_kernel(
            name="omlx_verify_attn_gqa_combine",
            input_names=["o_part", "ml_part", "params"],
            output_names=["out"],
            source=_GQA_COMBINE,
        )
    template = [("T_", queries.dtype), ("G", group), ("KVH", kv_heads)]
    o_part, ml_part = _GQA_KERNELS["partial"](
        inputs=[fused, keys, values, params],
        template=template,
        grid=(kv_heads * 256, n_splits, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (n_splits, kv_heads, _WIDE_MAX_ROWS * group, dim),
            (n_splits, kv_heads, _WIDE_MAX_ROWS * group, 2),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    (out,) = _GQA_KERNELS["combine"](
        inputs=[o_part, ml_part, params],
        template=template,
        grid=(256, _WIDE_MAX_ROWS * group, kv_heads),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, heads, q_len, dim)],
        output_dtypes=[queries.dtype],
    )
    return out


_GQA_READY = None


def _gqa_ready() -> bool:
    """Whether this OS and GPU compile and run the tensor-op kernel."""
    global _GQA_READY
    if _GQA_READY is None:
        try:
            q = mx.zeros((1, 2, 2, 256), dtype=mx.bfloat16)
            kv = mx.zeros((1, 1, _GQA_MIN_KEYS, 256), dtype=mx.bfloat16)
            mx.eval(_gqa_causal_sdpa(q, kv, kv, 1.0))
            _GQA_READY = True
        except Exception:
            logger.info(
                "Tensor-op verify attention unavailable; using simdgroup kernels"
            )
            _GQA_READY = False
    return _GQA_READY


def _split_rule(shape, dtype, quant, device, *, kdtype, cache, **extra):
    if shape[0] != 1:
        return "batch"
    if cache is not None and hasattr(cache, "bits"):
        return "quantized-cache"
    if dtype not in (mx.float16, mx.bfloat16):
        return "dtype"
    if dtype != kdtype:
        return "dtype-mixed"
    if shape[-1] != 256 or quant[-1] != 256:
        return "head-dim"
    q_heads = shape[-3]
    kv_heads = quant[-3]
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        return "gqa"
    if _VECTOR_ROW_BUDGET // (q_heads // kv_heads) <= 0:
        return "budget"
    if shape[-2] > quant[-2]:
        return "rows"
    return None


select.register("verify.sdpa", "split", _split_rule)


def _eligible(queries, keys, cache) -> int:
    """Return the vector-kernel row limit (>0) when this call is ours."""
    # A turboquant-quantized cache hands back `_QuantizedStateProxy` objects
    # (exposes .shape, deliberately not .ndim, to avoid dequantizing — see
    # mlx_vlm.turboquant). That's exactly the "quantized caches" case this
    # patch already means to delegate to the original path below, but the
    # attribute access below used to run before the `hasattr(cache, "bits")`
    # guard could rule it out, so it crashed instead of falling through.
    if getattr(queries, "ndim", None) != 4 or getattr(keys, "ndim", None) != 4:
        return 0
    # One query row (every decode step) is the stock call by design, not a decline.
    if queries.shape[-2] <= 1:
        return 0
    if not select.accepts(
        "verify.sdpa",
        "split",
        queries.shape,
        queries.dtype,
        keys.shape,
        kdtype=keys.dtype,
        cache=cache,
    ):
        return 0
    return _VECTOR_ROW_BUDGET // (queries.shape[-3] // keys.shape[-3])


def verify_attention(queries, keys, values, scale, limit: int):
    """The verify-width causal attention this seam serves (``limit`` from ``_eligible``)."""
    q_len = queries.shape[-2]
    wide_from = min(limit + 1, _WIDE_MIN_ROWS)
    if _MODEL_ROW_EXACT or is_row_exact_armed():
        # MLX's vector kernel scores each query row exactly like a one-row decode call on the
        # same kernel plan; the tile kernels below round probabilities differently.
        return _row_exact_causal_sdpa(queries, keys, values, scale, limit)
    if (
        q_len <= _WIDE_MAX_ROWS
        and keys.shape[-2] >= _GQA_MIN_KEYS
        and queries.shape[1] // keys.shape[1] <= _GQA_MAX_GROUP
        and _gqa_ready()
    ):
        return _gqa_causal_sdpa(queries, keys, values, scale)
    if wide_from <= q_len <= _WIDE_MAX_ROWS and keys.shape[-2] >= 8:
        return _wide_causal_sdpa(queries, keys, values, scale)
    return _chunked_causal_sdpa(queries, keys, values, scale, limit)


def _note_split_miss(queries, keys) -> None:
    """Counted: a dense batch-1 verify window the split-verify seam does not take (stock attention)."""
    from yunshu_engine import fallbacks

    fallbacks.record(
        "verify_sdpa_split_unsupported",
        lambda: (
            f"queries={tuple(queries.shape)} keys={tuple(keys.shape)} dtype={queries.dtype}: stock attention"
        ),
    )


def apply_qwen35_verify_sdpa_split_patch(model, verifier) -> bool:
    global _PATCHED
    if not mx.metal.is_available():
        return False

    try:
        from mlx_vlm.models.qwen3_5 import language as q35_lang
    except ImportError:
        return False

    seam = "_qwen3_5_left_padded_attention"
    original = getattr(q35_lang, seam, None)
    if original is None:
        logger.debug("verify-split: target-verify seam not found; patch skipped")
        return False

    def patched_target_verify_attention(
        queries,
        keys,
        values,
        *,
        cache,
        scale,
        mask,
    ):
        # Only the batch-1 dense-cache shape is ours; a batch with real left
        # padding (or anything unexpected) keeps the original behavior.
        if mask is None or (isinstance(mask, str) and mask == "causal"):
            limit = _eligible(queries, keys, cache)
            if limit and getattr(cache, "left_padding", None) is None:
                try:
                    out = verify_attention(queries, keys, values, scale, limit)
                    _log_engaged(queries.shape[-2])
                    return out
                except Exception:
                    logger.warning(
                        "verify-split attention failed; falling back",
                        exc_info=True,
                    )
            elif (
                not limit
                and getattr(queries, "ndim", 0) == 4
                and queries.shape[0] == 1
                and queries.shape[-2] > 1
                # quantized caches and padded batches are other paths by design
                and not hasattr(cache, "bits")
                and getattr(cache, "left_padding", None) is None
            ):
                _note_split_miss(queries, keys)
        return original(queries, keys, values, cache=cache, scale=scale, mask=mask)

    from yunshu_engine.blocks.owned import bind_globals

    helpers = verifier._helpers()
    _PATCHES.setattr(helpers, seam, patched_target_verify_attention)
    for _, module in model.named_modules():
        bind_globals(module, {seam: patched_target_verify_attention})
    _PATCHED = True
    logger.info("Qwen3.5/3.6 verify-width causal vector attention patch applied")
    return True


def uninstall_qwen35_verify_sdpa_split_patch() -> None:
    """Put back the module's own left-padded attention."""
    global _PATCHED
    _PATCHES.restore()
    _PATCHED = False


install_registry.register(
    "kernels.omlx.verify_sdpa_split",
    uninstall_qwen35_verify_sdpa_split_patch,
    patches=_PATCHES,
)
