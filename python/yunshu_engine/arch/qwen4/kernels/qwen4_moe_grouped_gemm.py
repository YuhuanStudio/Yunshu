# SPDX-License-Identifier: Apache-2.0
# Upstream (derived): raullenchai/Rapid-MLX (Apache-2.0), rapid_mlx/kernels/moe_grouped_gemm.py @ 270ea4bf (vendor.json)
"""Bit-exact affine q4/g64 grouped GEMM for the Qwen4 MoE prefill experts (M5 tensor units).

Derived from raullenchai/Rapid-MLX (https://github.com/raullenchai/Rapid-MLX, Apache-2.0),
file rapid_mlx/kernels/moe_grouped_gemm.py @ 270ea4bf ("M5 grouped GEMM for MoE prefill
experts (+5% prefill, bit-exact)", the commit that added this file). The Metal sources
(_MPP_HEADER, _AFFINE_LOADER, _B1_SOURCE), the tile builder and the probe are copied verbatim;
the probe compares the kernel against ``mx.gather_qmm(..., sorted_indices=True)`` on the same
weights, bit for bit, both through the row map and on pre-sorted rows.

Local changes: the NVFP4 loader and its ``global_scale`` admission are not copied (the Qwen4
checkpoint's routed experts are affine q4 group 64; inkling2 is a different family). The
environment kill switch and ``runtime_context`` generation read are replaced by the one device
gate (``gpu_probe`` caps: NAX-qualified M5 generation, non-paravirtual, macOS and MLX the
kernel was qualified on); the in-process probe cache becomes ``gpu_probe.certified`` (a pass is
remembered per device fingerprint, a failure is sticky in-process and re-probed next process).
The admission reasons keep the upstream names, except the hardware one ("device_caps").
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Any

import mlx.core as mx

from yunshu_engine.kernels import gpu_probe

logger = logging.getLogger(__name__)

Tiles = tuple[mx.array, mx.array]

_MPP_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define UNROLL _Pragma("clang loop unroll(full)")
struct BaseNAXFrag {
    static inline void mma(thread vec<float, 8>& c0, thread vec<float, 8>& c1,
                           thread const vec<bfloat, 8>& av, thread const vec<bfloat, 8>& b0,
                           thread const vec<bfloat, 8>& b1) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto c = op.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
        UNROLL for (int i = 0; i < 8; ++i) { a[i]=av[i]; b[i]=b0[i]; b[i+8]=b1[i]; c[i]=c0[i]; c[i+8]=c1[i]; }
        op.run(a, b, c);
        UNROLL for (int i = 0; i < 8; ++i) { c0[i] = c[i]; c1[i] = c[i + 8]; }
    }
};
"""

# The loader uses BM=BN=BK=64 and one uint4 (32 weights) per thread (upstream had two; the NVFP4 one is not ported).
_AFFINE_LOADER = r"""
// Fixed BM=BN=BK=64, WM=4, WN=1: each of 128 threads loads one uint4 (32 q4 weights).
template<int K, int N> struct StagedWeightLoader {
    const device uint* w; const device bfloat *scales, *biases; int row, local_row, col; uint4 packed; float scale, bias;
    StagedWeightLoader(const device uint* wp, const device bfloat* sp, const device bfloat* bp, int expert, int n0, int tid)
        : w(wp), scales(sp), biases(bp), local_row((tid * 32) >> 6), row(n0 + ((tid * 32) >> 6)), col((tid * 32) & 63) {
        w += size_t(expert) * N * (K / 8); scales += size_t(expert) * N * (K / 64); biases += size_t(expert) * N * (K / 64); }
    void fetch(int k) thread {
        packed = *((const device uint4*)(w + size_t(row) * (K / 8) + (k + col) / 8));
        scale = float(scales[size_t(row) * (K / 64) + k / 64]); bias = float(biases[size_t(row) * (K / 64) + k / 64]); }
    void store(threadgroup bfloat* dst) const thread {
        UNROLL for (int wi = 0; wi < 4; ++wi) {
            uint word = packed[wi]; vec<bfloat, 8> v;
            UNROLL for (int j = 0; j < 8; ++j) v[j] = bfloat(fma(scale, float((word >> (4 * j)) & 15u), bias));
            *((threadgroup vec<bfloat, 8>*)(dst + local_row * 72 + col + wi * 8)) = v; } } };
"""

_B1_SOURCE = r"""
const uint3 tid = threadgroup_position_in_grid; if (tid.y >= total_tiles[0]) return;
const int expert = tile_meta[tid.y * 3], y_row = tile_meta[tid.y * 3 + 1], row_count = tile_meta[tid.y * 3 + 2], n0 = tid.x * 64;
const int lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const int sm = sg * 16, rows = min(16, row_count - sm); threadgroup bfloat Ws[2 * 64 * 72];
StagedWeightLoader<K, N> loader_w(W, scales, quant_params, expert, n0, sg * 32 + lane); const device bfloat* xp[2];
UNROLL for (int h = 0; h < 2; ++h) {
    int src = y_row + min(sm + fm + h * 8, row_count - 1); if constexpr (USE_ROW_MAP) src = tok_idx[src];
    xp[h] = X + size_t(src) * K + fn; }
vec<float, 8> C[4]; UNROLL for (int j = 0; j < 4; ++j) C[j] = vec<float, 8>(0.0f);
vec<bfloat, 4> a_cur[4][2], a_next[4][2]; loader_w.fetch(0); loader_w.store(Ws);
if (rows > 0) { UNROLL for (int s = 0; s < 4; ++s) {
    a_cur[s][0] = *((const device vec<bfloat, 4>*)(xp[0] + s * 16));
    a_cur[s][1] = *((const device vec<bfloat, 4>*)(xp[1] + s * 16)); } }
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int k = 0, step = 0; k < K; k += 64, ++step) {
    const bool more = k + 64 < K; if (more) loader_w.fetch(k + 64);
    if (rows > 0) {
        const int kn = more ? (k + 64) : k;
        UNROLL for (int s = 0; s < 4; ++s) {
            a_next[s][0] = *((const device vec<bfloat, 4>*)(xp[0] + kn + s * 16));
            a_next[s][1] = *((const device vec<bfloat, 4>*)(xp[1] + kn + s * 16)); }
        const threadgroup bfloat* ws = Ws + (step & 1) * 64 * 72 + fm * 72 + fn;
        UNROLL for (int s = 0; s < 4; ++s) {
            vec<bfloat, 8> a; UNROLL for (int c = 0; c < 4; ++c) { a[c] = a_cur[s][0][c]; a[4+c] = a_cur[s][1][c]; }
            UNROLL for (int j = 0; j < 4; j += 2) {
                const threadgroup bfloat* p0 = ws + (j * 16) * 72 + s * 16, *p1 = p0 + 16 * 72; vec<bfloat, 8> b0, b1;
                UNROLL for (int h = 0; h < 2; ++h) {
                    auto u0 = *((const threadgroup vec<bfloat, 4>*)(p0 + h * 8 * 72));
                    auto u1 = *((const threadgroup vec<bfloat, 4>*)(p1 + h * 8 * 72));
                    UNROLL for (int c = 0; c < 4; ++c) { b0[h*4+c] = u0[c]; b1[h*4+c] = u1[c]; } }
                BaseNAXFrag::mma(C[j], C[j+1], a, b0, b1); } }
        UNROLL for (int s = 0; s < 4; ++s) { a_cur[s][0] = a_next[s][0]; a_cur[s][1] = a_next[s][1]; } }
    if (more) loader_w.store(Ws + ((step + 1) & 1) * 64 * 72);
    threadgroup_barrier(mem_flags::mem_threadgroup); }
if (rows <= 0) return;
UNROLL for (int h = 0; h < 2; ++h) {
    int r = sm + fm + h * 8; if (r < row_count) {
        device bfloat* yp = Y + size_t(y_row + r) * N + n0 + fn;
        UNROLL for (int j = 0; j < 4; ++j)
            *((device vec<bfloat, 4>*)(yp + j * 16)) = {
                bfloat(C[j][h*4+0]), bfloat(C[j][h*4+1]), bfloat(C[j][h*4+2]), bfloat(C[j][h*4+3])}; } }
"""


@cache
def _gemm_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_grouped_gemm",
        input_names=[
            "X",
            "W",
            "scales",
            "quant_params",
            "tok_idx",
            "tile_meta",
            "total_tiles",
        ],
        output_names=["Y"],
        header=_MPP_HEADER + _AFFINE_LOADER,
        source=_B1_SOURCE,
        ensure_row_contiguous=True,
    )


@cache
def _build_tiles_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_build_tiles",
        input_names=["expert_offsets"],
        output_names=["tile_meta", "total_tiles"],
        source=r"""
        uint t=thread_position_in_threadgroup.x, lane=t&31u, sg=t>>5; threadgroup uint sums[8];
        uint s=(t<E)?expert_offsets[t]:0u, e=(t<E)?expert_offsets[t+1]:0u;
        uint cnt=(t<E)?(e-s+63u)/64:0u, p=simd_prefix_exclusive_sum(cnt);
        if (lane==31u) sums[sg]=p+cnt; threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg==0u) { uint v=(lane<8u)?sums[lane]:0u, sp=simd_prefix_exclusive_sum(v); if (lane<8u) sums[lane]=sp; }
        threadgroup_barrier(mem_flags::mem_threadgroup); uint base=p+sums[sg];
        if (t<E) {
            for (uint j=0; j<cnt; ++j) {
                uint row=s+j*64; tile_meta[(base+j)*3]=t;
                tile_meta[(base+j)*3+1]=row; tile_meta[(base+j)*3+2]=min(uint(64),e-row); }
            if (t==E-1u) total_tiles[0]=base+cnt; }
        """,
    )


def build_tiles(expert_offsets: mx.array, m: int) -> Tiles:
    """One (expert, first sorted row, row count) triple per 64-row tile of every expert."""
    e = expert_offsets.size - 1
    meta, total = _build_tiles_kernel()(
        inputs=[expert_offsets],
        template=[("E", e)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m // 64 + e, 3), (1,)],
        output_dtypes=[mx.uint32] * 2,
    )
    return meta, total


def decline_reason(
    proj: Any, x_dtype: mx.Dtype, num_experts: int, m: int, *, probe: bool = True
) -> str | None:
    """Why this projection cannot run on the grouped GEMM (None when it can).

    The same rules as upstream: one (bits, group size) the kernel reads, no bias, the quantized
    weight triples of the expected shapes and dtypes, at least 16 rows, and the hardware gate —
    here ``gpu_probe`` caps' NAX qualification (generation 17/18 fragment layout, non-paravirtual,
    macOS >= 26.2, the NAX kernels in the installed MLX) instead of upstream's raw generation read.
    """
    if not gpu_probe.caps().nax_qualified:
        return "device_caps"
    if x_dtype != mx.bfloat16:
        return "dtype"
    if m < 16 or not 1 <= num_experts <= 256:
        return "dims"
    if (
        getattr(proj, "mode", "") != "affine"
        or getattr(proj, "bits", None) != 4
        or getattr(proj, "group_size", None) != 64
    ):
        return "quant"
    if getattr(proj, "bias", None) is not None:
        return "bias"
    w, s, b = (getattr(proj, name, None) for name in ("weight", "scales", "biases"))
    if w is None or s is None or w.ndim != 3 or s.ndim != 3:
        return "weights"
    e, n, kp = w.shape
    k = kp * 8
    valid = e == num_experts and n > 0 and n % 64 == 0 and k > 0 and k % 64 == 0
    if not valid or s.shape != (e, n, k // 64):
        return "dims"
    if w.dtype != mx.uint32:
        return "dtype"
    if b is None or b.ndim != 3:
        return "weights"
    if (s.dtype, b.dtype) != (mx.bfloat16, mx.bfloat16):
        return "dtype"
    if b.shape != s.shape:
        return "dims"
    return "probe_failed" if probe and not _probed() else None


_PROBED: dict[str, bool] = {}


def _probed() -> bool:
    """The affine self-test, once per process (a stored pass makes it a dict read; a failure is
    sticky here so a persistently broken kernel is not re-probed on every layer of every chunk)."""
    if "affine" not in _PROBED:
        ok = gpu_probe.certified("qwen4_moe_grouped_gemm_affine", _run_probe)
        _PROBED["affine"] = ok
        if not ok:
            logger.warning(
                "Qwen4 grouped MoE GEMM probe failed; keeping the stock gather path"
            )
    return _PROBED["affine"]


def _launch_gemm(
    x: mx.array,
    proj: Any,
    m: int,
    tok_idx: mx.array | None,
    tiles: Tiles,
) -> mx.array:
    _, n, kp = proj.weight.shape
    rows = tiles[1] if tok_idx is None else tok_idx
    out: mx.array = _gemm_kernel()(
        inputs=[x, proj.weight, proj.scales, proj.biases, rows, *tiles],
        template=[("K", kp * 8), ("N", n), ("USE_ROW_MAP", tok_idx is not None)],
        grid=(n // 64 * 128, tiles[0].shape[0], 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


def _run_probe() -> bool:
    """The upstream self-test: the kernel's output equals ``gather_qmm(sorted_indices=True)``
    bit for bit (viewed as uint8), both reading X through the row map and on pre-sorted rows."""
    from types import SimpleNamespace

    x = (mx.arange(512).reshape(8, 64) % 19 - 9).astype(mx.bfloat16) / 16
    w, s, b = mx.quantize(
        mx.sin(mx.arange(8192).reshape(2, 64, 64)).astype(mx.bfloat16), 64, 4
    )
    proj = SimpleNamespace(weight=w, scales=s, biases=b)
    tok = mx.tile(mx.arange(8, dtype=mx.uint32), 2)
    idx = mx.repeat(mx.arange(2, dtype=mx.uint32), 8)
    tiles = build_tiles(mx.array([0, 8, 16], mx.uint32), 16)
    expected = mx.gather_qmm(
        x[tok, None, :],
        w,
        s,
        b,
        rhs_indices=idx,
        transpose=True,
        group_size=64,
        bits=4,
        mode="affine",
        sorted_indices=True,
    )
    expected = expected.reshape(16, 64).view(mx.uint8)
    return all(
        mx.array_equal(
            _launch_gemm(a, proj, 16, rows, tiles).view(mx.uint8), expected
        ).item()
        for a, rows in ((x, tok), (x[tok], None))
    )


def moe_grouped_gemm(
    x: mx.array,
    proj: Any,
    expert_offsets: mx.array,
    m: int,
    *,
    tok_idx: mx.array | None = None,
    tiles: Tiles | None = None,
) -> mx.array | None:
    """The (m, n) grouped output: X's rows read through ``tok_idx`` (or pre-sorted rows), one
    tile group per expert span of ``expert_offsets``. None when the admission declines."""
    if decline_reason(proj, x.dtype, expert_offsets.size - 1, m) is not None:
        return None
    k = proj.weight.shape[-1] * 8
    if x.shape[-1] != k or (
        x.size != m * k
        if tok_idx is None
        else tok_idx.size != m or tok_idx.dtype != mx.uint32
    ):
        return None
    return _launch_gemm(
        x, proj, m, tok_idx, build_tiles(expert_offsets, m) if tiles is None else tiles
    )
