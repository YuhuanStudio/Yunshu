# Upstream (derived): ml-explore/mlx (MIT), quantized_nax.h qmm_t_nax_tgp_impl @ v0.32.3
"""Split-invariant NAX quantized matmul over MLX's own (raw) weight layout.

MLX 0.32.3's ``qmm_t_nax_tgp_impl`` with its stock ``QuantizedBlockLoader``, instantiated with ONE tile configuration
for every M: a row's K tiles and float accumulation order never depend on how many rows share the call, so a 64-row block
computes the same bits at any position of any run. No new weight layout (decode keeps the raw-layout kernels, no copy);
the M tail is padded to the tile height like ``nax_prefill.split_matmul``. Group sizes 32 / 64 / 128 and 2..8 bits are
whatever the installed header instantiates; shapes the tile cannot take stay on MLX's own quantized matmul.
"""

from __future__ import annotations

import hashlib
from functools import cache
from typing import Any

import mlx.core as mx

from . import nax_prefill

BM = 64  # the one tile height (rows); M is padded up to a multiple of it
BN = 64
WM = 2
WN = 2
BK = 64
BITS = (2, 3, 4, 5, 6, 8)
GROUPS = (32, 64, 128)


def eligible(m: int, k: int, n: int, bits: int, group: int) -> bool:
    """The shapes the fixed tile takes: K a multiple of the K tile and of the group, a width the stock kernel
    instantiates; narrow outputs (below one 16-column fragment) stay on the stock matmul."""
    return bool(
        nax_prefill.enabled()
        and m > 0
        and bits in BITS
        and group in GROUPS
        and k % BK == 0
        and k % group == 0
        and n >= 16
        and n % 8 == 0
    )


@cache
def compiled(bits: int, group: int, aligned_n: bool) -> Any:
    header = nax_prefill.header()
    source = f"""    threadgroup bfloat Ws[{BN} * ({BK} + 8)];
    qmm_t_nax_tgp_impl<bfloat, {group}, {bits}, {str(aligned_n).lower()}, {BM}, {BK}, {BN}, {WM}, {WN}>(
        W, S, B, X, Y, Ws, dims[0], dims[1], dims[2],
        threadgroup_position_in_grid, thread_index_in_threadgroup,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
    """
    name = "nax_raw_" + hashlib.sha256((header + source).encode()).hexdigest()[:16]
    return mx.fast.metal_kernel(
        name=name,
        input_names=["X", "W", "S", "B", "dims"],
        output_names=["Y"],
        header=header,
        source=source,
    )


@cache
def dimensions(k: int, n: int, m: int) -> mx.array:
    dims = mx.array([k, n, m], dtype=mx.int32)
    mx.eval(dims)
    return dims


def matmul(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    group: int,
) -> mx.array:
    """``x`` [M, K] bf16 times the MLX-layout quantized weight [N, K] (transposed): [M, N] bf16, any M."""
    m, k = x.shape
    n = int(scales.shape[0])
    padded = ((m + BM - 1) // BM) * BM
    if padded != m:
        x = mx.pad(x, [(0, padded - m), (0, 0)])
    kernel = compiled(bits, group, n % BN == 0)
    out = kernel(
        inputs=[x, weight, scales, biases, dimensions(k, n, padded)],
        grid=(-(-n // BN) * 32, (padded // BM) * WN, WM),
        threadgroup=(32, WN, WM),
        output_shapes=[(padded, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out[:m]
