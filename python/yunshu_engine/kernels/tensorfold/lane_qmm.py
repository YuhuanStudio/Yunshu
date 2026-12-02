"""Row-exact 2- to 8-bit lane matmul with hardware-selected MPP fragment layouts: a group's fma order follows the weight shape, not M."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from .. import gpu_probe
from .inputs import ints

MAX_ROWS = 128         # rows the lane kernel accepts in one call
ROW_BLOCK = 32         # rows per threadgroup above 32 rows (one 32-row op per weight group)
NT = 32                # output columns per simdgroup tile
BITS = (2, 3, 4, 5, 6, 8)   # weight widths the lane matmul takes (MLX affine; all but 4-bit in groups of 64)

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_XSUM = r"""
  const int M = mdims[0], MP = mdims[1];
  const uint m = thread_position_in_grid.y;
  const uint g = thread_position_in_grid.x;
  if (g >= K / GS || int(m) >= MP) return;
  float acc = 0.0f;
  if (int(m) < M) for (int i = 0; i < GS; i++) acc += float(X[m * K + g * GS + i]);
  XS[g * MP + m] = acc;
"""

# Element coordinates belong to the cooperative tensor, not the SIMD lane.
# M3 and M5 use different fragment layouts for the same descriptor.
_MAIN = r"""
  const ushort lane = thread_index_in_simdgroup;
  const ushort sg = simdgroup_index_in_threadgroup;     // K slice
  const int M = mdims[0], MP = mdims[1];
  constexpr int KG = K / GS;
  constexpr int NF = NT / 16;
  const int n0 = threadgroup_position_in_grid.x * NT;
  const int rb = threadgroup_position_in_grid.y * 16 * TMR;   // first row of this threadgroup's row block
  const int g_begin = (sg * KG) / SK;
  const int g_end = ((sg + 1) * KG) / SK;

  // one op for all TMR 16-row blocks: each row gets the 16-row op's bits
  constexpr auto desc = matmul2d_descriptor(16 * TMR, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X + (int64_t)rb * K, dextents<int32_t, 2>(K, M - rb));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tB((device uchar*)Wq, dextents<int32_t, 2>(K, N));

  float C[TMR][NF * 8];
  for (int t = 0; t < TMR; t++) for (int i = 0; i < NF * 8; i++) C[t][i] = 0.0f;
  for (int g = g_begin; g < g_end; g++) {
    auto a = tA.slice(g * GS, 0);
    auto b = tB.slice(g * GS, n0);
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, P);

    for (int i = 0; i < TMR * NF * 8; i++) {
      auto ids = P.get_multidimensional_index(i);
      const int col = n0 + ids[0], row = rb + ids[1];
      const vec<bfloat, 2> sb = col < N
          ? as_type<vec<bfloat, 2>>(((const device uint*)SBt)[g * N + col])
          : vec<bfloat, 2>(0);
      const float xs = row < MP ? XS[g * MP + row] : 0.0f;
      C[i / (NF * 8)][i % (NF * 8)] = fma(float(sb[0]), P[i],
          fma(float(sb[1]), xs, C[i / (NF * 8)][i % (NF * 8)]));
    }
  }
  // K slices are added in slice order, one 16-row block at a time
  threadgroup float part[(SK > 1 ? SK - 1 : 1) * NF * 8 * 32];
  for (int t = 0; t < TMR; t++) {
    if (SK > 1) {
      if (sg > 0) for (int i = 0; i < NF * 8; i++) part[((sg - 1) * NF * 8 + i) * 32 + lane] = C[t][i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0)
        for (int s2 = 1; s2 < SK; s2++) for (int i = 0; i < NF * 8; i++) C[t][i] += part[((s2 - 1) * NF * 8 + i) * 32 + lane];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0) {
      auto a = tA.slice(0, 0);
      auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(tB), float>();
      for (int i = 0; i < NF * 8; i++) {
        auto ids = P.get_multidimensional_index(t * NF * 8 + i);
        const int m = rb + ids[1], n = n0 + ids[0];
        if (m < M && n < N) Y[m * N + n] = static_cast<bfloat>(C[t][i]);
      }
    }
  }
"""

# Tiled weights (``tile_weight``): column tile t's group g is one contiguous NT x GS block. Same values, same op.
_MAIN_TILED = _MAIN.replace(
    "    auto b = tB.slice(g * GS, n0);\n",
    "    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(\n"
    "        (device uchar*)Wq + (int64_t)(threadgroup_position_in_grid.x * KG + g) * (NT * GS / 2), dextents<int32_t, 2>(GS, NT));\n")
assert _MAIN_TILED != _MAIN

# 64-wide tiles: two simdgroups run each group's 16 TMR x 64 op together; every output keeps _MAIN_TILED's arithmetic.
_COOP = r"""
  const ushort sg = simdgroup_index_in_threadgroup;
  const ushort slice = sg >> 1;                                  // K slice: a pair of simdgroups each
  const ushort tip = ushort(thread_position_in_threadgroup.x) - slice * 64;   // thread within its pair
  const int M = mdims[0], MP = mdims[1];
  constexpr int KG = K / GS;
  const int n0 = threadgroup_position_in_grid.x * 64;
  const int rb = threadgroup_position_in_grid.y * 16 * TMR;       // first row of this threadgroup's row block
  const int g_begin = (slice * KG) / SK;
  const int g_end = ((slice + 1) * KG) / SK;
  constexpr auto desc = matmul2d_descriptor(16 * TMR, 64, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<2>> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X + (int64_t)rb * K, dextents<int32_t, 2>(K, M - rb));
  auto a0 = tA.slice(0, 0);
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0((device uchar*)Wq, dextents<int32_t, 2>(GS, 64));
  auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  constexpr int CAP = 16 * TMR;                                  // 16 TMR x 64 outputs over 64 threads
  short ecol[CAP], erow[CAP];
  for (int i = 0; i < CAP; i++) { auto ids = P.get_multidimensional_index(i); ecol[i] = ids[0]; erow[i] = ids[1]; }
  float C[CAP];
  for (int i = 0; i < CAP; i++) C[i] = 0.0f;
  const device uint* sbw = (const device uint*)SBt;              // (s, b) bf16 pairs, [g][n]
  for (int g = g_begin; g < g_end; g++) {
    auto a = tA.slice(g * GS, 0);
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
        (device uchar*)Wq + (int64_t)(threadgroup_position_in_grid.x * KG + g) * (64 * GS / 2), dextents<int32_t, 2>(GS, 64));
    op.run(a, b, P);
    for (int i = 0; i < CAP; i++) {
      const vec<bfloat, 2> sb = as_type<vec<bfloat, 2>>(sbw[g * N + n0 + ecol[i]]);
      const float xs = !EDGE || rb + erow[i] < MP ? XS[g * MP + rb + erow[i]] : 0.0f;     // EDGE: see _MAIN
      C[i] = fma(float(sb[0]), P[i], fma(float(sb[1]), xs, C[i]));
    }
  }
  // K slices added in slice order, 16 outputs a thread at a time (the buffer stays within 28 KB at 8 slices)
  threadgroup float part[(SK > 1 ? SK - 1 : 1) * 16 * 64];
  if (SK > 1)
    for (int c0 = 0; c0 < CAP; c0 += 16) {
      if (slice > 0) for (int i = 0; i < 16; i++) part[((slice - 1) * 16 + i) * 64 + tip] = C[c0 + i];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (slice == 0)
        for (int s2 = 1; s2 < SK; s2++) for (int i = 0; i < 16; i++) C[c0 + i] += part[((s2 - 1) * 16 + i) * 64 + tip];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  if (slice == 0)
    for (int i = 0; i < CAP; i++) {
      const int m = rb + erow[i], n = n0 + ecol[i];
      if (m < M) Y[m * N + n] = static_cast<bfloat>(C[i]);
    }
"""
AB_FLAG = [False]                                    # The engine can switch kernel variants between rounds.
SELF_SUM = [True]       # one live row (plain decode): the main kernel sums the row's groups itself instead of a separate xsum dispatch

# The xsum kernel's sequential per-group sum, done by the main kernel for the one live row: lane l sums group g_begin + l (+ 32 ...)
# of its own K slice in the same order (acc += float(X[i]), i = 0..GS-1), so every XS value is bit-identical to the xsum kernel's.
_SS_SUMS = r"""
  threadgroup float xs_all[KG];
  for (int gl = g_begin + int(lane); gl < g_end; gl += 32) {
    float acc = 0.0f;
    for (int i = 0; i < GS; i++) acc += float(X[gl * GS + i]);
    xs_all[gl] = acc;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
"""
_SS_NEEDLE = "  const int g_end = ((sg + 1) * KG) / SK;\n"
_SS_XS0 = "      const float xs0 = live ? XS[g * MP + rb + t * 16 + fm] : 0.0f;\n"
_SS_XS1 = "      const float xs1 = live ? XS[g * MP + rb + t * 16 + fm + 8] : 0.0f;\n"


_SS_OK: dict[bool, bool] = {}


def _self_sum_ok(tiled: bool) -> bool:
    """Whether the active variant's body takes the in-kernel group sums (memoized: this runs per projection)."""
    if tiled not in _SS_OK:
        _SS_OK[tiled] = self_sum_source(_MAIN_TILED if tiled else _MAIN) is not None
    return _SS_OK[tiled]


def self_sum_source(main: str) -> str | None:
    """``main`` (the M5 fragment kernel body) with its XS reads replaced by in-kernel group sums of the one live row (row 0, M == 1);
    None when the body is not the M5 one (the portable variant keeps the xsum dispatch)."""
    if any(main.count(x) != 1 for x in (_SS_NEEDLE, _SS_XS0, _SS_XS1)):
        return None
    out = main.replace(_SS_NEEDLE, _SS_NEEDLE + _SS_SUMS)
    out = out.replace(_SS_XS0, "      const float xs0 = (rb + t * 16 + fm == 0) ? xs_all[g] : 0.0f;\n")
    return out.replace(_SS_XS1, "      const float xs1 = 0.0f;\n")


_kernels: dict[str, Any] = {}


def _named(base: str, source: str) -> str:
    """Kernel names carry a hash of their source: MLX caches compiled kernels by name."""

    import hashlib

    return f"{base}_{hashlib.sha256((_HEADER + source).encode()).hexdigest()[:16]}"


class _Baked:
    """Bake template integers into source to avoid MLX's per-call regex, caching each constant set under its source hash."""

    def __init__(self, base: str, body: str, inputs: list[str], outputs: list[str]) -> None:
        self.base, self.body, self.inputs, self.outputs = base, body, inputs, outputs
        self.compiled: dict[tuple, Any] = {}

    def __call__(self, *, template: Any = (), **kwargs: Any) -> Any:
        key = tuple(template)
        run = self.compiled.get(key)
        if run is None:
            source = "".join(f"  constexpr int {k} = {int(v)};\n" for k, v in key) + self.body
            run = self.compiled[key] = mx.fast.metal_kernel(name=_named(self.base, source), input_names=self.inputs,
                                                            output_names=self.outputs, source=source, header=_HEADER)
        return run(**kwargs)


_VARIANT: str | None = None


def _generation(architecture: str) -> int | None:
    return gpu_probe.parse_architecture(architecture)[0]


def _resolve_variant() -> str:
    """Choose once; no hardware lookup or variant branch on the matmul hot path."""
    global _VARIANT, _MAIN, _MAIN_TILED, _COOP
    if _VARIANT is None:  # decided by the GPU (gpu_probe), never by the caller's default device
        _VARIANT = "m5" if gpu_probe.caps().m5_fragments else "portable"
        if _VARIANT == "m5":
            from . import lane_m5, lane_widen, lane_widen_m5

            _MAIN, _COOP = lane_m5._MAIN, lane_m5._COOP
            _MAIN_TILED = _MAIN.replace(
                "    auto b = tB.slice(g * GS, n0);\n",
                "    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(\n"
                "        (device uchar*)Wq + (int64_t)(threadgroup_position_in_grid.x * KG + g) * (NT * GS / 2), dextents<int32_t, 2>(GS, NT));\n",
            )
            lane_widen.NIBBLES, lane_widen.BYTES = (
                lane_widen_m5.NIBBLES,
                lane_widen_m5.BYTES,
            )
    return _VARIANT


def _kernel(name: str) -> Any:
    if name not in _kernels:
        _resolve_variant()
        if name == "xsum":
            _kernels[name] = _Baked("lane_qmm_xsum", _XSUM, ["X", "mdims"], ["XS"])
        else:
            from . import lane_widen

            if name == "bytes8":
                from . import lane_m5

                source = lane_m5.direct_bytes(lane_widen.BYTES)
            else:
                source = {"coop": _COOP, "main_tiled": _MAIN_TILED, "main": _MAIN, "lowbit": lane_widen.NIBBLES,
                          "bytes": lane_widen.BYTES, "main_tiled_ss": self_sum_source(_MAIN_TILED),
                          "main_ss": self_sum_source(_MAIN)}[name]
            if name.endswith("_ss"):
                _kernels[name] = _Baked("lane_qmm_" + name, source, ["X", "Wq", "SBt", "mdims"], ["Y"])
            else:
                _kernels[name] = _Baked("lane_qmm_" + name, source, ["X", "XS", "Wq", "SBt", "mdims"], ["Y"])
    return _kernels[name]


_mdims_cache: dict[tuple[int, int], mx.array] = {}
_xs_cache: dict[Any, tuple[mx.array, mx.array]] = {}


def _mdims(m: int, mp: int) -> mx.array:
    key = (m, mp)
    if key not in _mdims_cache:
        _mdims_cache[key] = ints((m, mp))
    return _mdims_cache[key]


def split_k(n: int, k: int) -> int:
    """K slices for an (n, k) weight: fixed by the shape, never by the row count."""

    tiles = -(-n // NT)
    sk = 1
    while sk < 8 and tiles * sk < 1024 and (k // 64) // (sk * 2) >= 8:
        sk *= 2
    return sk


def pack_scales(scales: mx.array, biases: mx.array) -> mx.array:
    """(N, K/GS) scales and biases -> (K/GS, N, 2) bf16 pairs, group-major."""

    return mx.stack([scales.T, biases.T], axis=-1).astype(mx.bfloat16)


def tile_weight(weight: mx.array, nt: int = NT, group: int = 64, *, bits: int) -> mx.array:
    """MLX's packed (N, K*bits/32) weight regrouped [N/nt][K/group][nt columns x a group's words], same bytes."""
    # bits must be the weight's: a 3-bit weight's shape can be a 4-bit one's of another K

    n, kw, w = int(weight.shape[0]), int(weight.shape[1]), group * bits // 32
    return mx.contiguous(weight.reshape(n // nt, nt, kw // w, w).transpose(0, 2, 1, 3).reshape(n, kw))


def lane_word_index(o: int, g32: int, kg64: int, bits: int, nt: int = NT) -> int:
    """Flat index (in 32-bit words) into a tiled weight of the first word of input chunk ``g32`` (32 inputs) of
    output row ``o``: [N/nt][K/64 groups][nt columns x a group's words], a 64-group being ``2 * bits`` words and a
    chunk half of one. The Metal readers of the fused kernels use the same expression."""
    return (((o // nt) * kg64 + g32 // 2) * nt + o % nt) * (2 * bits) + (g32 % 2) * bits


def lane_scale_index(o: int, g32: int, n: int) -> int:
    """Flat index of the (scale, bias) pair of output row ``o`` for input chunk ``g32`` in ``pack_scales`` output
    ((K/64, N, 2) pairs, group-major): the pair's scale at the returned index, its bias right after."""
    return ((g32 // 2) * n + o) * 2


def untile_weight(weight: mx.array, nt: int = NT, group: int = 64, *, bits: int) -> mx.array:
    """``tile_weight`` undone: MLX's packed layout again."""

    n, kw, w = int(weight.shape[0]), int(weight.shape[1]), group * bits // 32
    return mx.contiguous(weight.reshape(n // nt, kw // w, nt, w).transpose(0, 2, 1, 3).reshape(n, kw))


def weight_bits(weight: mx.array, k: int) -> int:
    """The bit width of a packed ``weight`` for K inputs (words a row = K * bits / 32)."""

    words = int(weight.shape[1])
    if k <= 0 or (words * 32) % k:
        raise ValueError(f"a packed weight of {words} words a row does not fit K = {k}")
    return words * 32 // k


def readable(bits: int, group_size: int, mode: str = "affine") -> bool:
    """Whether the lane matmul reads MLX weights of this width, group size and mode."""

    return mode == "affine" and bits in BITS and group_size in ((32, 64) if bits == 4 else (64,))


# Metal 4 tensor ``slice()`` at a byte offset of 2 GiB or more lands 4 GiB low on M5 / macOS 26.6
# (llama.cpp #28748; mlx2 b9db287). The untiled kernels slice the whole [N, K] weight tensor at
# column offset n0, so a weight whose last tile starts that deep must not run them.
SLICE_OFFSET_LIMIT = 2**31


def max_tensor_slice_offset(n: int, k: int, bits: int, *, tiled: bool = False, nt: int = NT) -> int:
    """Upper bound in bytes of the offset the kernels pass to a tensor ``slice()`` for an (n, k) weight.

    Tiled weights (and the 64-wide coop kernel) build each tile's tensor from a 64-bit pointer, so
    only their small in-row slices remain; untiled ones slice ``tB`` at the last tile's first row,
    bounded here by that row plus one whole row (a safe over-count).
    """
    row_bytes = (int(k) * int(bits) + 7) // 8
    if tiled:
        return row_bytes
    last_n0 = ((max(int(n), 1) - 1) // int(nt)) * int(nt)
    return (last_n0 + 1) * row_bytes


def slice_offset_ok(n: int, k: int, bits: int, *, tiled: bool = False, nt: int = NT) -> bool:
    """False when the lane kernel's tensor slices would reach SLICE_OFFSET_LIMIT: route to stock. A direct check: it runs per projection on the decode path, where a selector call would add Python calls per round."""
    return max_tensor_slice_offset(n, k, bits, tiled=tiled, nt=nt) < SLICE_OFFSET_LIMIT


def supports(weight: mx.array, scales: mx.array, x: mx.array, bits: int, group_size: int, mode: str,
             *, tiled: bool = False, nt: int = NT) -> bool:
    if not readable(bits, group_size, mode):
        return False
    if x.dtype != mx.bfloat16 or scales.dtype != mx.bfloat16 or weight.dtype != mx.uint32 or weight.ndim != 2:
        return False
    k = int(x.shape[-1])
    n = int(weight.shape[0])
    return (k % 64 == 0 and int(weight.shape[1]) * 32 == k * bits and n % 4 == 0
            and slice_offset_ok(n, k, bits, tiled=tiled, nt=nt))



def _lane_schedule(bits: int, n: int, k: int, rows: int, group: int, nt: int = 32) -> str:
    """Use already-byte weights directly only on the certified M5 drafter shapes."""
    if bits != 8 or _VARIANT != "m5" or group != 64 or nt != 32:
        return "default"
    shapes = ((5120, 25600), (1280, 5120), (5120, 17408), (17408, 5120),
              (34816, 5120), (4096, 5120), (1024, 5120), (2048, 5120),
              (10240, 5120), (5120, 4096))
    if (n, k) in shapes and (1 <= rows <= 16 or ((n, k) == (5120, 25600) and 1 <= rows <= 32)):
        return "direct8"
    return "default"


def lane_matmul(x: mx.array, weight: mx.array, sbt: mx.array, *, tiled: bool = False,
                sk: int | None = None, nt: int = NT, group: int = 64, row_block: int | None = None, row_limit: int = MAX_ROWS, prefill_narrow: bool = False) -> mx.array:
    """x (..., K) bf16 times the packed ``weight`` (N, K*bits/32) transposed, rows <= MAX_ROWS, tiled or not."""

    K = int(x.shape[-1])
    N = int(weight.shape[0])
    lead = x.shape[:-1]
    x2 = x.reshape(-1, K)
    M = int(x2.shape[0])
    if x.dtype != mx.bfloat16:
        raise ValueError(f"lane_matmul takes a bfloat16 input, got {x.dtype}")
    if weight.dtype != mx.uint32 or weight.ndim != 2:
        raise ValueError(f"lane_matmul takes a 2-D uint32 packed weight, got {weight.dtype} {tuple(weight.shape)}")
    if K % group:
        raise ValueError(f"lane_matmul: K = {K} is not a multiple of the group size {group}")
    if tuple(sbt.shape) != (K // group, N, 2):
        raise ValueError(f"lane_matmul: packed scales {tuple(sbt.shape)} do not match (K/group, N, 2) = {(K // group, N, 2)}")
    if M == 0:      # an empty row set launches no kernel (a zero-size grid is undefined on Metal)
        return mx.zeros((*lead, N), dtype=mx.bfloat16)
    if prefill_narrow:
        if not (N < 256 and 512 < M <= 8192 and M % 128 == 0 and group == 64 and row_block == 32):
            raise ValueError("long narrow prefill requires aligned rows, group64 and the original 32-row block")
        row_limit = 8192
    elif not 1 <= row_limit <= 512:
        raise ValueError("lane_matmul row_limit must be in 1..512")
    if row_limit < M:
        raise ValueError(f"lane_matmul takes at most {row_limit} rows, got {M}")
    bits = weight_bits(weight, K)
    if not slice_offset_ok(N, K, bits, tiled=tiled, nt=nt if tiled else NT):
        raise ValueError(f"lane_matmul: tensor slice offsets of an untiled {N}x{K} {bits}-bit weight reach 2 GiB "
                         "(Metal slice() bug); the caller must stay on MLX's quantized matmul")
    if not readable(bits, group):
        raise ValueError(f"lane_matmul takes {'/'.join(map(str, BITS))}-bit weights in groups of 64 (4-bit also 32), "
                         f"got {bits}-bit in groups of {group}")
    if bits != 4:
        if K % 64 or N % 4:
            raise ValueError(f"{bits}-bit weights need K a multiple of 64 and N a multiple of 4, got K={K}, N={N}")
        if tiled and int(nt) != NT:
            raise ValueError(f"{bits}-bit weights tile {NT} columns wide, got {nt}")
        if sk and int(sk) > 8:    # threadgroup memory: the stage and partial sums of each slice
            raise ValueError(f"{bits}-bit weights take at most 8 K slices (split_k's largest), got {sk}")
    MP = 16 * ((M + 15) // 16)
    KG = K // group
    mdims = _mdims(M, MP)
    # inputs shared by several projections: their group sums once (the entry holds x alive)
    key = id(x) if group == 64 else (id(x), group)
    hit = _xs_cache.get(key)
    selfsum = (bits == 4 and M == 1 and group == 64 and SELF_SUM[0] and _VARIANT == "m5" and not (hit is not None and hit[0] is x)
               and _self_sum_ok(bool(tiled)) and (not tiled or int(nt) == NT))
    if selfsum:
        xs = None
    elif hit is not None and hit[0] is x:
        xs = hit[1]
    else:
        xs = _kernel("xsum")(inputs=[x2, mdims], template=[("K", K), ("GS", group)], grid=(KG, MP, 1),
                             threadgroup=(min(KG, 256), 1, 1), output_shapes=[(KG, MP)],
                             output_dtypes=[mx.float32])[0]
        _xs_cache[key] = (x, xs)
        while len(_xs_cache) > 4:
            _xs_cache.pop(next(iter(_xs_cache)))
    sk = int(sk) if sk else split_k(N, K)       # a column's bits follow K and sk (lane_fuse's stacks)
    nt = int(nt) if tiled else NT
    block = int(row_block) if row_block else (MP if MP <= ROW_BLOCK else ROW_BLOCK)
    edge = int(MP % block != 0)     # a bound check only where the last block passes MP (33-48, 65-80, 97-112 rows)
    if bits != 4:
        if tiled and N % NT:
            raise ValueError(f"tiled weights need N to be a multiple of {NT}, got {N}")
        name = "lowbit" if bits < 4 else "bytes"
        if bits == 8 and tiled and _lane_schedule(bits, N, K, M, group, nt) == "direct8":
            name = "bytes8"
        y = _kernel(name)(inputs=[x2, xs, weight, sbt, mdims],
                              template=[("TMR", block // 16), ("N", N), ("K", K), ("NT", NT), ("SK", sk),
                                        ("BITS", bits), ("TILED", int(bool(tiled)))],
                              grid=(-(-N // NT) * 32 * sk, -(-MP // block), 1), threadgroup=(32 * sk, 1, 1),
                              output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]
        return y.reshape(*lead, N)
    if nt == 64:
        y = _kernel("coop")(inputs=[x2, xs, weight, sbt, mdims],
                            template=[("TMR", block // 16), ("N", N), ("K", K), ("SK", sk), ("GS", group),
                                      ("EDGE", edge)],
                            grid=((N // 64) * 64 * sk, -(-MP // block), 1), threadgroup=(64 * sk, 1, 1),
                            output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]
        return y.reshape(*lead, N)
    if tiled and N % nt:
        raise ValueError(f"tiled weights need N to be a multiple of {nt}, got {N}")
    if selfsum and nt == NT:
        y = _kernel("main_tiled_ss" if tiled else "main_ss")(
            inputs=[x2, weight, sbt, mdims],
            template=[("TMR", block // 16), ("N", N), ("K", K), ("NT", nt), ("SK", sk), ("GS", group), ("EDGE", edge)],
            grid=(-(-N // nt) * 32 * sk, -(-MP // block), 1), threadgroup=(32 * sk, 1, 1),
            output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]
        return y.reshape(*lead, N)
    y = _kernel("main_tiled" if tiled else "main")(inputs=[x2, xs, weight, sbt, mdims],
                        template=[("TMR", block // 16), ("N", N), ("K", K), ("NT", nt), ("SK", sk), ("GS", group),
                                  ("EDGE", edge)],
                        grid=(-(-N // nt) * 32 * sk, -(-MP // block), 1), threadgroup=(32 * sk, 1, 1),
                        output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]
    return y.reshape(*lead, N)


def one_row_plan(n: int, k: int, *, tiled: bool, nt: int, sk: int | None, group: int, bits: int) -> tuple | None:
    """What ``lane_matmul`` would launch for one live row of a (n, k) projection, as constants (kernel name, template, grid,
    threadgroup, output shape), or None when that call would not be the in-kernel group-sum main kernel. ``lane_matmul_one`` runs it."""
    if bits != 4 or group != 64 or (tiled and int(nt) != NT):
        return None
    _resolve_variant()
    if not (SELF_SUM[0] and _VARIANT == "m5" and _self_sum_ok(bool(tiled))):
        return None
    nt = int(nt) if tiled else NT
    if nt != NT or (tiled and n % nt) or not slice_offset_ok(n, k, bits, tiled=tiled, nt=nt):
        return None
    sk = int(sk) if sk else split_k(n, k)
    template = (("TMR", 1), ("N", n), ("K", k), ("NT", nt), ("SK", sk), ("GS", group), ("EDGE", 0))
    return ("main_tiled_ss" if tiled else "main_ss", template, (-(-n // nt) * 32 * sk, 1, 1), (32 * sk, 1, 1), (1, n))


def lane_matmul_one(x: mx.array, x2: mx.array, weight: mx.array, sbt: mx.array, plan: tuple) -> mx.array | None:
    """``lane_matmul`` for one row with ``plan`` (``one_row_plan``) already validated by a first full call: the same kernel, template
    and grid, none of the per-call checks. ``x`` is the caller's array (the group-sum cache key), ``x2`` its (1, K) view. None when the
    cache holds this input's group sums or in-kernel sums are off: the caller takes the full path."""
    hit = _xs_cache.get(id(x))
    if (hit is not None and hit[0] is x) or not SELF_SUM[0]:
        return None
    name, template, grid, group, shape = plan
    return _kernel(name)(inputs=[x2, weight, sbt, _mdims(1, 16)], template=template, grid=grid, threadgroup=group,
                         output_shapes=[shape], output_dtypes=[mx.bfloat16])[0]


_READY: list[bool] = []


def ready() -> bool:
    """Whether the lane matmul is certified on this process's GPU. The probe and its self-test run under
    the GPU stream (``gpu_probe``): a first call made while the default device was the CPU used to cache
    "not ready" / the portable variant for the whole process."""
    with gpu_probe.gpu_scope():
        return _ready()


def _ready() -> bool:
    """Admit known hardware and certify unknown GPU / Metal compiler layouts once.

    Known M1-M4 use portable coordinates; known M5 uses its proven fragments.
    Compilation alone does not certify an unknown fragment layout. Use
    nonzero, asymmetric data, narrow tails, widened codes and both row blocks;
    compare every row bitwise with a singleton and numerically with stock QMM.
    Failure leaves the engine on its existing sg8 / exact-row path.
    """
    _resolve_variant()
    if not _READY:
        _READY.append(gpu_probe.certified("lane_qmm", _selftest))
    return _READY[0]


def _selftest() -> bool:
    """The certification run, once per device + OS + MLX (``gpu_probe.certified``; it replaced the list of generations admitted untested)."""
    try:
        k = 512
        x = ((mx.arange(33 * k).reshape(33, k) % 29 - 14) / 16).astype(mx.bfloat16)
        for bits, n, group in ((4, 48, 64), (4, 64, 32), (2, 16, 64),
                               (3, 48, 64), (5, 16, 64), (6, 48, 64), (8, 64, 64)):
            w = ((mx.arange(n * k).reshape(n, k) % 37 - 18) / 128).astype(mx.bfloat16)
            weight, scales, biases = mx.quantize(w, group_size=group, bits=bits)
            sbt = pack_scales(scales, biases)
            y = lane_matmul(x, weight, sbt, group=group)
            one = lane_matmul(x[:1], weight, sbt, group=group)
            ref = mx.quantized_matmul(x, weight, scales, biases, transpose=True,
                                      group_size=group, bits=bits)
            if not mx.array_equal(y[:1], one).item():
                raise RuntimeError("tensor-op rows differ from singleton")
            if not (mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))) < 0.05).item():
                raise RuntimeError("tensor-op result differs from reference")
        return True
    except Exception:
        return False


# -- what the lane matmul takes (the per-instance route is blocks/linear.LaneLinear; no class-wide QuantizedLinear patch) --


def takes(module: Any) -> bool:
    """Whether the lane matmul takes a QuantizedLinear: a width and group size it reads, bf16 scales."""

    return readable(module.bits, module.group_size, getattr(module, "mode", "affine")) \
        and module["scales"].dtype == mx.bfloat16


def uncovered(model: Any) -> dict[str, int]:
    """The model's linear layers and head the lane matmul does not take, by kind ({"6-bit g32": 17, ...})."""

    import mlx.nn as nn

    counts: dict[str, int] = {}
    for _, module in model.named_modules():
        if isinstance(module, nn.QuantizedLinear):
            if takes(module):
                continue
            mode = getattr(module, "mode", "affine")
            kind = f"{module.bits}-bit g{module.group_size}" + ("" if mode == "affine" else f" {mode}")
            kind += "" if module["scales"].dtype == mx.bfloat16 else f" {module['scales'].dtype} scales"
        elif isinstance(module, nn.Linear):
            kind = "unquantized"
        else:
            continue
        counts[kind] = counts.get(kind, 0) + 1
    language_model = getattr(model, "language_model", model)
    if getattr(getattr(language_model, "args", None), "tie_word_embeddings", False):
        counts["tied embedding head"] = 1        # embed_tokens.as_linear: MLX's kernel, not a QuantizedLinear
    return counts


def warm(model: Any, *, rows: tuple[int, ...] = (1, 17, 33)) -> int:
    """Compile every kernel variant the model's projections will use (one per shape and row tile)."""

    import mlx.nn as nn

    seen: set[tuple[int, ...]] = set()
    outs = []
    for _, module in model.named_modules():
        if not isinstance(module, nn.QuantizedLinear) or getattr(module, "_lane_sbt", None) is None:
            continue
        n, k = int(module["weight"].shape[0]), int(module["weight"].shape[1]) * 32 // module.bits
        key = (n, k, module.bits, module.group_size, getattr(module, "_lane_tiled", False),
               getattr(module, "_lane_nt", NT))
        if key in seen:
            continue
        seen.add(key)
        for m in rows:
            outs.append(lane_matmul(mx.zeros((m, k), dtype=mx.bfloat16), module["weight"], module._lane_sbt,
                                    tiled=getattr(module, "_lane_tiled", False), nt=getattr(module, "_lane_nt", NT),
                                    group=module.group_size))
    mx.eval(outs)
    return len(seen)


__all__ = ["BITS", "MAX_ROWS", "lane_matmul", "pack_scales", "readable", "split_k", "supports", "takes",
           "tile_weight", "uncovered", "untile_weight", "warm", "weight_bits"]
