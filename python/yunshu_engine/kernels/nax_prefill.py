# Upstream (derived): ml-explore/mlx (MIT), quantized_nax.h / steel/gemm/nax.h @ 14dc9c673 (MLX main after 0.32.4)
"""Native NAX QMM arithmetic over lane-tiled weights and paired scales/biases.

Only the input loader and M tile change. K tiles and float accumulation order
remain MLX main's (qmm_t_nax_tgp_impl, k_end == K). Unsupported devices/versions/shapes retain stock QMM.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import logging
import re
from functools import cache
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from .. import engagement
from . import gpu_probe, scope, select


@cache
def header() -> str:
    root = Path(str(importlib.metadata.distribution("mlx").locate_file("mlx/include")))
    seen = set()

    def expand(name: str) -> str:
        if name in seen:
            return ""
        seen.add(name)
        text = (root / name).read_text()
        text = re.sub(
            r'^\s*#include "([^"]+)"', lambda m: expand(m[1]), text, flags=re.M
        )
        return text.replace("#pragma once", "")

    # mx.fast.metal_kernel prepends metal::utils(); avoid defining it twice.
    expand("mlx/backend/metal/kernels/utils.h")
    result = "\n".join(
        expand("mlx/backend/metal/kernels/" + name)
        for name in (
            "steel/gemm/gemm.h",
            "steel/gemm/nax.h",
            "steel/gemm/loader.h",
            "quantized_nax.h",
        )
    )
    # Custom-kernel inputs use device buffers. Scalar arguments here need no
    # address-space reference; passing values leaves the arithmetic unchanged.
    result = re.sub(
        r"const constant int& ([KNM])\b(?!\s*\[\[buffer)", r"const int \1", result
    )
    return result


@cache
def lane_header(kgw: int = 0) -> str:
    """Same native QMM arithmetic; replace only its input layout loader.

    kgw: the weight's K groups of 64 when the matmul reads only its leading K (a strided view of a
    wider tiled weight, no copy); 0 means the weight is exactly K wide."""
    h = header()
    point = h.index("METAL_FUNC void qmm_t_nax_tgp_impl")
    start = h.rfind("template <", 0, point)
    opening = h.index("{", point)
    depth = 1
    end = opening + 1
    while depth:
        depth += (h[end] == "{") - (h[end] == "}")
        end += 1
    body = h[start:end].replace("qmm_t_nax_tgp_impl", "nax_prefill_lane_tgp_impl")
    begin = body.index("  using loader_w_t = QuantizedBlockLoader<")
    finish = body.index(";", begin) + 1
    body = (
        body[:begin]
        + "  using loader_w_t = NaxLaneLoader<T, BN, BK_padded, WM * WN * SIMD_SIZE, bits>;"
        + body[finish:]
    )
    for shift in (
        "  wl += y_col * K_w;",
        "  scales += y_col * K_g;",
        "  biases += y_col * K_g;",
    ):
        if body.count(shift) != 1:
            raise RuntimeError("unsupported installed MLX QMM helper")
        body = body.replace(shift, "")
    old = "loader_w_t loader_w(wl, scales, biases, K, Ws, simd_gid, simd_lid);"
    if body.count(old) != 1:
        raise RuntimeError("unsupported installed MLX loader signature")
    body = body.replace(
        old, "loader_w_t loader_w(wl, scales, K, N, y_col, Ws, simd_gid, simd_lid);"
    )
    loader = r"""
template<typename T, short BN, short LD, short TG, short bits>
struct NaxLaneLoader {
  MLX_MTL_CONST short PF = get_pack_factor<bits, 8>();
  MLX_MTL_CONST short BP = get_bytes_per_pack<bits>();
  MLX_MTL_CONST short CP = 64 / PF;
  MLX_MTL_CONST short READS = BN * CP / TG;
  const device uint8_t* W;
  const device T* SB;
  threadgroup T* dst;
  const int KG, N, n, bi, bj;
  int g;
  NaxLaneLoader(const device uint8_t* w, const device T* sb,
      int k, int ncols, int n0, threadgroup T* ws, int sg, int lane) thread
    : W(w), SB(sb),
      dst(ws + (READS * (sg*32+lane) / CP)*LD + (READS*(sg*32+lane)%CP)*PF),
      KG(KGW_GROUPS), N(ncols), n(n0+READS*(sg*32+lane)/CP),
      bi(READS*(sg*32+lane)/CP), bj(READS*(sg*32+lane)%CP), g(0) {}
  void load_unsafe() const thread {
    const device uint8_t* src = W + (((n/32)*KG+g)*32+n%32)*(64*bits/8) + bj*BP;
    const T scale = SB[2*(g*N+n)], bias = SB[2*(g*N+n)+1];
    for(int i=0;i<READS;i++) dequantize<T,PF,bits>(src+i*BP,scale,bias,dst+i*PF);
  }
  void load_safe(short2 dims) const thread {
    if(bi < dims.y) load_unsafe();
    else for(int i=0;i<READS*PF;i++) dst[i] = T(0);
  }
  void next() thread { g++; }
};
"""
    loader = loader.replace("KGW_GROUPS", str(kgw) if kgw else "k/64")
    return h + loader + body


@cache
def compiled(
    bits: int, bm: int, bn: int, wm: int, wn: int, lane: bool, kgw: int = 0
) -> Any:
    import mlx.core as mx

    h = lane_header(kgw) if lane else header()
    fn = "nax_prefill_lane_tgp_impl" if lane else "qmm_t_nax_tgp_impl"
    scale_ptr, bias_ptr = ("SB", "SB+1") if lane else ("S", "B")
    source = f"""    threadgroup bfloat Ws[{bn} * (64 + 8)];
    {fn}<bfloat, 64, {bits}, true, bfloat, {bm}, 64, {bn}, {wm}, {wn}>(
        W, {scale_ptr}, {bias_ptr}, X, Y, Ws, dims[0], dims[1], dims[2], dims[0],
        threadgroup_position_in_grid, thread_index_in_threadgroup,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
    """
    name = "nax_prefill_tile_" + hashlib.sha256((h + source).encode()).hexdigest()[:16]
    return mx.fast.metal_kernel(
        name=name,
        input_names=["X", "W", "S", "B", "dims"]
        if not lane
        else ["X", "W", "SB", "dims"],
        output_names=["Y"],
        header=h,
        source=source,
    )


@cache
def dimensions(k: int, n: int, m: int) -> mx.array:
    import mlx.core as mx

    dims = mx.array([k, n, m], dtype=mx.int32)
    mx.eval(dims)
    return dims


def make(
    mx: Any,
    x: mx.array,
    q: mx.array,
    scales: Any,
    biases: Any,
    *,
    bits: int,
    bm: int,
    bn: int,
    wm: int = 2,
    wn: int = 2,
    sbt: Any = None,
    kgw: int = 0,
) -> Any:
    m, k = x.shape
    n = scales.shape[0] if sbt is None else sbt.shape[1]
    if k % 64 or n % bn or m % bm:
        raise ValueError("tile sweep requires fully aligned inputs")
    kernel = compiled(bits, bm, bn, wm, wn, sbt is not None, kgw)
    dims = dimensions(k, n, m)

    def run():
        return kernel(
            inputs=[x, q, scales, biases, dims] if sbt is None else [x, q, sbt, dims],
            grid=((n // bn) * 32, (m // bm) * wn, wm),
            threadgroup=(32, wn, wm),
            output_shapes=[(m, n)],
            output_dtypes=[mx.bfloat16],
        )[0]

    return run


_enabled = False
_dispatches = 0
# 11-11 probe: NAX lane matmul == mx.quantized_matmul bitwise for 2/3/4/5/6/8 bits (stock NAX skips 2-bit)
LANE_BITS = (2, 3, 4, 5, 6, 8)
logger = logging.getLogger(__name__)


def enable() -> bool:
    """Enable only the measured MLX/device pair; failed ABI checks keep stock."""
    global _enabled, _dispatches
    if scope.put("nax_enabled", False):
        _enabled = False
    _dispatches = 0
    if not mlx_supported():
        return False
    if not m5_class():
        return False
    try:
        lane_header()
    except (OSError, ValueError, RuntimeError):
        return False
    if scope.put("nax_enabled", True):
        _enabled = True
    return True


def mlx_supported() -> bool:
    """MLX 0.32.3 or newer; the lane header ABI check in ``enable`` refuses an incompatible build."""
    return gpu_probe.caps().mlx_nax_qualified


def m5_class() -> bool:
    """The NAX tensor units MLX can use (``gpu_probe.DeviceCaps.nax``: generation, macOS >= 26.2, the metallib's NAX kernels) on a generation
    these kernels were measured on (17 / 18): an unmeasured generation fails closed."""
    c = gpu_probe.caps()
    return bool(c.nax and c.m5_fragments)


def enabled() -> bool:
    return _enabled


def _set_enabled(value: bool) -> None:
    global _enabled
    _enabled = bool(value)


scope.bind("nax_enabled", enabled, _set_enabled, False)


def disable() -> None:
    global _enabled, _dispatches
    if scope.put("nax_enabled", False):
        _enabled = False
    _dispatches = 0


def record_dispatch(m: int, k: int, n: int, bits: int) -> None:
    global _dispatches
    if not _dispatches:
        logger.info("NAX prefill engaged: rows=%d K=%d N=%d bits=%d", m, k, n, bits)
    _dispatches += 1
    engagement.count("prefill_kernels")


@cache
def arithmetic_id() -> str:
    source = (
        lane_header()
        + "bm128-bn64-bk64;bm64-if-M>4096-K>8192;narrow32-gt512-aligned128-v1"
    )
    return "nax-lane-" + hashlib.sha256(source.encode()).hexdigest()[:16]


def device_caps() -> frozenset:
    """The capabilities ``kernels.select`` rules read, from the process state: ``"nax"`` while the NAX prefill kernels are enabled."""
    return _CAPS_NAX if enabled() else _CAPS_NONE


_CAPS_NAX = frozenset({"nax"})
_CAPS_NONE: frozenset = frozenset()


def _atom_rule(
    shape: tuple,
    dtype: Any,
    quant: Any,
    device: frozenset,
    *,
    tiled: bool = False,
    **extra: Any,
) -> str | None:
    (m, k, n), (bits, group) = shape, quant
    if "nax" not in device:
        return "no-nax"
    if not 512 < m <= 8192:
        return "rows"
    if m % 128:
        return "rows-align"
    if k % 64:
        return "k-tile"
    if not 256 <= n < 100_000:
        return "n-range"
    if n % 64:
        return "n-width"
    if bits not in LANE_BITS:
        return "bits"
    if group != 64:
        return "group"
    if not tiled:
        return "untiled"
    return None


select.register("nax.lane", "atom", _atom_rule)


def _tail_rule(
    shape: tuple,
    dtype: Any,
    quant: Any,
    device: frozenset,
    *,
    tiled: bool = False,
    **extra: Any,
) -> str | None:
    """Short stock-QMM tails: 513..2048 rows, padded up to whole 128-row atoms, then the atom rule on the padded count."""
    m, k, n = shape
    if not 512 < m <= 2048:
        return "tail-rows"
    return _atom_rule(
        (((m + 127) // 128) * 128, k, n), dtype, quant, device, tiled=tiled
    )


def _split_rule(
    shape: tuple,
    dtype: Any,
    quant: Any,
    device: frozenset,
    *,
    tiled: bool = False,
    **extra: Any,
) -> str | None:
    """Same qualified weights as full atoms, for any prompt length 1..8192 (the atom rule on a 640-row stand-in)."""
    m, k, n = shape
    if not 0 < m <= 8192:
        return "split-rows"
    return _atom_rule((640, k, n), dtype, quant, device, tiled=tiled)


def _narrow_rule(
    shape: tuple, dtype: Any, quant: Any, device: frozenset, **extra: Any
) -> str | None:
    (m, k, n), (bits, group) = shape, quant
    if "nax" not in device:
        return "no-nax"
    if not 512 < m <= 8192:
        return "rows"
    if m % 128:
        return "rows-align"
    if k % 64:
        return "k-tile"
    if not 0 < n < 256:
        return "n-range"
    if bits not in LANE_BITS:
        return "bits"
    if group != 64:
        return "group"
    return None


select.register("nax.lane", "tail", _tail_rule)
select.register("nax.lane", "split", _split_rule)
select.register("nax.lane", "narrow", _narrow_rule)


def eligible(m: int, k: int, n: int, bits: int, group: int, tiled: bool) -> bool:
    return select.accepts(
        "nax.lane", "atom", (m, k, n), None, (bits, group), device_caps(), tiled=tiled
    )


def tail_eligible(m: int, k: int, n: int, bits: int, group: int, tiled: bool) -> bool:
    """Short stock-QMM tails can use padded native tiles without untiling.

    Keep <=512 rows on the invariant lane arithmetic. Only the row loader is
    padded; canonical prompt spans and the reduction order stay unchanged.
    """
    return select.accepts(
        "nax.lane", "tail", (m, k, n), None, (bits, group), device_caps(), tiled=tiled
    )


def tail_matmul(x: mx.array, weight: mx.array, sbt: mx.array, *, bits: int) -> mx.array:
    rows = x.shape[0]
    if 512 < rows < 640:
        # A turn-two suffix just above one atom otherwise computes five M128
        # tiles. M64 needs only nine tiles at 532 rows, with identical K loops.
        padded = ((rows + 63) // 64) * 64
        if padded != rows:
            x = mx.pad(x, [(0, padded - rows), (0, 0)])
        record_dispatch(padded, x.shape[1], sbt.shape[1], bits)
        return cast(
            mx.array,
            make(mx, x, weight, None, None, bits=bits, bm=64, bn=64, sbt=sbt)(),
        )[:rows]
    padded = ((rows + 127) // 128) * 128
    if padded != rows:
        x = mx.pad(x, [(0, padded - rows), (0, 0)])
    return matmul(x, weight, sbt, bits=bits)[:rows]


def split_eligible(m: int, k: int, n: int, bits: int, group: int, tiled: bool) -> bool:
    """Same qualified weights as full NAX atoms, for any positive prompt length."""
    return select.accepts(
        "nax.lane", "split", (m, k, n), None, (bits, group), device_caps(), tiled=tiled
    )


def split_matmul(
    x: mx.array, weight: mx.array, sbt: mx.array, *, bits: int
) -> mx.array:
    """M64 tail of the full-atom NAX arithmetic, including one-row prompts."""
    rows, k = x.shape
    padded = ((rows + 63) // 64) * 64
    if padded != rows:
        x = mx.pad(x, [(0, padded - rows), (0, 0)])
    record_dispatch(padded, k, sbt.shape[1], bits)
    return cast(
        mx.array,
        make(mx, x, weight, None, None, bits=bits, bm=64, bn=64, sbt=sbt)(),
    )[:rows]


def narrow_eligible(m: int, k: int, n: int, bits: int, group: int) -> bool:
    return select.accepts(
        "nax.lane", "narrow", (m, k, n), None, (bits, group), device_caps()
    )


def tile_rows(m: int, k: int) -> int:
    """M tile of the lane QMM. K > 8192 (the down projections) is faster with 64 rows (measured at M=2048 and, before, M>4096;
    K=17408: 55.1 -> 58.2 TFLOP/s q4, 54.3 -> 56.6 q5 at M=2048); shorter K keeps 128.
    The tile never changes the K loop or accumulation order, so output bits are identical."""
    return 64 if k > 8192 else 128


def matmul(x: mx.array, weight: mx.array, sbt: mx.array, *, bits: int) -> mx.array:
    m, k = x.shape
    record_dispatch(m, k, sbt.shape[1], bits)
    bm = tile_rows(m, k)
    return cast(
        mx.array, make(mx, x, weight, None, None, bits=bits, bm=bm, bn=64, sbt=sbt)()
    )


def warmup(bits_used: set[int]) -> None:
    """Compile measured tile variants during model setup, before request TTFT."""
    if not _enabled:
        return
    x = mx.zeros((128, 64), dtype=mx.bfloat16)
    sbt = mx.zeros((1, 64, 2), dtype=mx.bfloat16)
    for bits in sorted(bits_used & {4, 5, 8}):
        weight = mx.zeros((64, 2 * bits), dtype=mx.uint32)
        for bm in (64, 128):
            mx.eval(make(mx, x, weight, None, None, bits=bits, bm=bm, bn=64, sbt=sbt)())
