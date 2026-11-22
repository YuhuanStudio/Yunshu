# Upstream (derived): ml-explore/mlx (MIT), steel/gemm/kernels/steel_gemm_fused_nax.h + steel/gemm/gemm_nax.h @ 14dc9c673
"""Split-invariant NAX dense bf16 matmul: ONE tile for every row count.

MLX picks the dense gemm tile / kernel from M, so a prompt row gets different bits in a 300-row span than in a 2048-row
chunk and ``split_stock`` pads short spans up to the stock floor (1025 rows on gemma4). This instantiates MLX's own
``gemm_loop`` (the loop body of ``steel_gemm_fused_nax``) with the tile the stock kernel uses at the full chunk, so its
arithmetic is the stock full-chunk arithmetic for any M; M is padded only up to a multiple of the tile height.
"""

from __future__ import annotations

import hashlib
import re
from functools import cache
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from . import gpu_probe, nax_prefill

# (BM, BN, BK, WM, WN): the stock full-chunk dense tile (dispatch trace of a 2048-row gemma4 prefill:
# steel_gemm_fused_nax_nt bm64_bn128_bk256_wm2_wn4)
STOCK_TILE = (64, 128, 256, 2, 4)
SK = 32


def tile_ok(tile: tuple[int, int, int, int, int]) -> bool:
    bm, bn, bk, wm, wn = tile
    return (
        bm % wm == 0
        and bn % wn == 0
        and (bm // wm) % 16 == 0
        and (bn // wn) % 16 == 0
        and bk % SK == 0
    )


def usable() -> bool:
    """The measured MLX / device pair (NAX tensor units on a generation the NAX kernels were measured on)."""
    caps = gpu_probe.caps()
    return bool(caps.mlx_nax_qualified and caps.nax and caps.m5_fragments)


def eligible(module: Any, dtype: Any) -> bool:
    """A bias-free-or-biased dense bf16 ``nn.Linear`` whose activations are bf16."""
    w = module.weight
    return bool(
        w.dtype == mx.bfloat16
        and dtype == mx.bfloat16
        and w.ndim == 2
        and int(w.shape[1]) % SK == 0
    )


def padded_rows(m: int, bm: int) -> int:
    return -(-m // bm) * bm


@cache
def _gemm_header() -> str:
    import importlib.metadata

    root = Path(str(importlib.metadata.distribution("mlx").locate_file("mlx/include")))
    text = (root / "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h").read_text()
    text = re.sub(r'^\s*#include "[^"]+"', "", text, flags=re.M)
    return nax_prefill.header() + "\n" + text.replace("#pragma once", "")


@cache
def compiled(
    tile: tuple[int, int, int, int, int], aligned_n: bool, aligned_k: bool
) -> Any:
    bm, bn, bk, wm, wn = tile
    sm, sn = bm // wm, bn // wn
    source = f"""
    const int K = dims[0];
    const int N = dims[1];
    const uint sg = simdgroup_index_in_threadgroup;
    const int c_row = int(threadgroup_position_in_grid.y) * {bm};
    const int c_col = int(threadgroup_position_in_grid.x) * {bn};
    const device bfloat* A = X + size_t(c_row) * K;
    const device bfloat* B = W + size_t(c_col) * K;
    device bfloat* D = Y + size_t(c_row) * N + c_col;
    const short tm = {sm} * short(sg / {wn});
    const short tn = {sn} * short(sg % {wn});
    A += size_t(tm) * K; B += size_t(tn) * K; D += size_t(tm) * N + tn;
    const short sgp_sn = {"short(" + str(sn) + ")" if aligned_n else "short(min(" + str(sn) + ", N - (c_col + tn)))"};
    auto Dtile = mlx::steel::gemm_loop<bfloat, {sm}, {sn}, {SK}, {bk}, false, true, true, {str(aligned_n).lower()}, {str(aligned_k).lower()}, float>(
        A, B, K, K, K, K / {bk}, short({sm}), sgp_sn);
    if (sgp_sn > 0) {{
        {"Dtile.store(D, N);" if aligned_n else "Dtile.store_safe(D, N, short2(sgp_sn, short(" + str(sm) + ")));"}
    }}
    """
    hdr = _gemm_header()
    name = "nax_dense_" + hashlib.sha256((hdr + source).encode()).hexdigest()[:16]
    return mx.fast.metal_kernel(
        name=name,
        input_names=["X", "W", "dims"],
        output_names=["Y"],
        header=hdr,
        source=source,
    )


@cache
def dimensions(k: int, n: int) -> mx.array:
    dims = mx.array([k, n], dtype=mx.int32)
    mx.eval(dims)
    return dims


def matmul(
    x: mx.array, weight: mx.array, tile: tuple[int, int, int, int, int] = STOCK_TILE
) -> mx.array:
    """``x`` [M, K] bf16 times the dense weight [N, K] transposed -> [M, N] bf16, any M, tile independent of M."""
    m, k = x.shape
    n = int(weight.shape[0])
    bm, bn, bk, wm, wn = tile
    mp = padded_rows(m, bm)
    if mp != m:
        x = mx.pad(x, [(0, mp - m), (0, 0)])
    kernel = compiled(tile, n % bn == 0, k % bk == 0)
    out = kernel(
        inputs=[x, weight, dimensions(k, n)],
        grid=(-(-n // bn) * 32 * wn * wm, mp // bm, 1),
        threadgroup=(32 * wn * wm, 1, 1),
        output_shapes=[(mp, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return cast(mx.array, out[:m])
