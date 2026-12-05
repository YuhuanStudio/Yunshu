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
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn

from ..blocks.owned import ClassSwaps
from . import gdn_prefill, install_registry, nax_prefill, select

_SWAPS = ClassSwaps()  # the projections this module swapped, for ``uninstall``

BM = 64  # the one tile height (rows); M is padded up to a multiple of it
BN = 64
WM = 2
WN = 2
BK = 64
BITS = (2, 3, 4, 5, 6, 8)
GROUPS = (32, 64, 128)


# The tile is chosen per SHAPE, never per M, from a sweep that checks every candidate against the stock matmul
# (modv2-slicek-naxsweep2, real Flash-Next shapes on the M5; 64x32 and 1x4 warp layouts returned wrong values and are
# excluded): 128x64 tiles with 2x2 warps match or beat stock at 512, 2048 and 8192 rows on every shape from N=320 up
# (N=320 K=10240: 4.2 / 24.5 / 44.4 TFLOP/s against stock 1.8 / 6.5 / 27.8) and beat 64x64 on all of them. Outputs
# narrower than SMALL_N are a few GFLOP: they keep the 64x64 tile.
SMALL_N = 256
SMALL_TILE = (BM, BN, WM, WN)
BIG_TILE = (128, 64, 2, 2)


def config_for(n: int, k: int, bits: int, group: int) -> tuple[int, int, int, int]:
    """The one tile (BM, BN, WM, WN) of a projection shape; independent of the row count by construction."""
    return SMALL_TILE if n < SMALL_N else BIG_TILE


def _rule(
    shape: tuple, dtype: Any, quant: Any, device: frozenset, **extra: Any
) -> str | None:
    """The shapes the fixed tile takes: K a multiple of the K tile and of the group, a width the stock kernel
    instantiates; narrow outputs (below one 16-column fragment) stay on the stock matmul."""
    (m, k, n), (bits, group) = shape, quant
    if "nax" not in device:
        return "no-nax"
    if m <= 0:
        return "rows"
    if bits not in BITS:
        return "bits"
    if group not in GROUPS:
        return "group"
    if k % BK or k % group:
        return "k-tile"
    if n < 16:
        return "n-narrow"
    if n % 8:
        return "n-width"
    return None


select.register("nax.raw", "tile", _rule)


def eligible(m: int, k: int, n: int, bits: int, group: int) -> bool:
    return select.accepts(
        "nax.raw", "tile", (m, k, n), None, (bits, group), nax_prefill.device_caps()
    )


def _tgp_impl_has_k_end(header: str) -> bool:
    """Whether the installed header's ``qmm_t_nax_tgp_impl`` takes ``k_end`` (MLX main) or not (0.32.3)."""
    at = header.find("METAL_FUNC void qmm_t_nax_tgp_impl(")
    if at < 0:
        raise RuntimeError("qmm_t_nax_tgp_impl not found in the NAX header")
    return "const int k_end" in header[at : at + 700]


@cache
def compiled(
    bits: int,
    group: int,
    aligned_n: bool,
    bm: int = BM,
    bn: int = BN,
    wm: int = WM,
    wn: int = WN,
) -> Any:
    header = nax_prefill.header()
    # MLX main added a ``typename U = T`` template parameter after ``aligned_N`` and a ``k_end`` argument after M
    # (the K the loop runs to: all of K here, as the stock kernel passes); 0.32.3 has neither
    out_t, k_end = (
        ("bfloat, ", " dims[0],") if _tgp_impl_has_k_end(header) else ("", "")
    )
    source = f"""    threadgroup bfloat Ws[{bn} * ({BK} + 8)];
    qmm_t_nax_tgp_impl<bfloat, {group}, {bits}, {str(aligned_n).lower()}, {out_t}{bm}, {BK}, {bn}, {wm}, {wn}>(
        W, S, B, X, Y, Ws, dims[0], dims[1], dims[2],{k_end}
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
    config: tuple[int, int, int, int] | None = None,
) -> mx.array:
    """``x`` [M, K] bf16 times the MLX-layout quantized weight [N, K] (transposed): [M, N] bf16, any M.

    ``config`` = (BM, BN, WM, WN): the one tile of this shape. It may depend on the shape (N, K, bits, group) and
    never on M, so a row's bits do not depend on the call's row count; M is padded to a multiple of BM."""
    m, k = x.shape
    n = int(scales.shape[0])
    bm, bn, wm, wn = config or config_for(n, k, bits, group)
    padded = ((m + bm - 1) // bm) * bm
    if padded != m:
        x = mx.pad(x, [(0, padded - m), (0, 0)])
    kernel = compiled(bits, group, n % bn == 0, bm, bn, wm, wn)
    out = kernel(
        inputs=[x, weight, scales, biases, dimensions(k, n, padded)],
        grid=(-(-n // bn) * 32, (padded // bm) * wn, wm),
        threadgroup=(32, wn, wm),
        output_shapes=[(padded, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return cast(mx.array, out[:m])


class NaxRawLinear(nn.QuantizedLinear):
    """A stock quantized projection whose calls inside split-invariant PREFILL math (a body span of a prompt) run the
    fixed-tile NAX matmul on the unchanged MLX-layout weight. Everything else (decode, verify, a prompt tail span, a
    model without split mode) is the stock call, so decode keeps its kernels and its memory. A shape the tile cannot
    take (a narrow output) runs the stock matmul in fixed ``BM``-row blocks: its weights are tiny, and a block of a
    fixed height has the same bits wherever it sits."""

    def __call__(self, x: mx.array) -> mx.array:
        if not (gdn_prefill.split_projection() and x.ndim >= 2):
            return cast(mx.array, super().__call__(x))
        group, bits = int(self.group_size), int(self.bits)
        k = int(self.scales.shape[1]) * group
        n = int(self.scales.shape[0])
        lead = x.shape[:-1]
        x2 = x.reshape(-1, k)
        dtype = x2.dtype
        if dtype != mx.bfloat16:
            x2 = x2.astype(mx.bfloat16)
        rows = int(x2.shape[0])
        if eligible(rows, k, n, bits, group) and self.get("biases") is not None:
            y = matmul(
                x2,
                self.weight,
                self.scales,
                cast(mx.array, self.biases),
                bits=bits,
                group=group,
            )
            if "bias" in self:
                y = y + self["bias"]
        else:
            y = mx.concatenate(
                [
                    nn.QuantizedLinear.__call__(self, x2[lo : lo + BM])
                    for lo in range(0, rows, BM)
                ],
                axis=0,
            )
        return y.reshape(*lead, n).astype(dtype)


# the prefill step: the stock matmul's kernel for a full chunk, which every run length is padded to
ROUTER_BLOCK = 2048


class DenseBlockLinear(nn.Linear):
    """A plain (unquantized) projection, the MoE router, whose calls inside split-invariant PREFILL math multiply
    ``ROUTER_BLOCK``-row blocks (the last block zero padded). The stock matmul picks its kernel by the row count, so a
    short run (a tail, a cut) takes another kernel than a full chunk; one fixed height gives every row the bits it
    gets in a full chunk, which is also what the unchanged stock call computes for a full prompt chunk (a 64-row block
    is a different, less accurate router: kld_ref_decode top-1 0.9406 against 0.9464). Everything else is the stock call."""

    def __call__(self, x: mx.array) -> mx.array:
        if not (gdn_prefill.split_projection() and x.ndim >= 2):
            return cast(mx.array, super().__call__(x))
        k = int(x.shape[-1])
        lead = x.shape[:-1]
        x2 = x.reshape(-1, k)
        rows = int(x2.shape[0])
        pad = -rows % ROUTER_BLOCK
        if pad:
            x2 = mx.concatenate([x2, mx.zeros((pad, k), dtype=x2.dtype)], axis=0)
        wt = self.weight.T
        y = mx.concatenate(
            [
                mx.matmul(x2[lo : lo + ROUTER_BLOCK], wt)
                for lo in range(0, rows + pad, ROUTER_BLOCK)
            ],
            axis=0,
        )[:rows]
        if "bias" in self:
            y = y + self["bias"]
        return y.reshape(*lead, y.shape[-1])


def _is_router(name: str) -> bool:
    """The MoE router (``mlp.gate``): the one unquantized projection whose row-count dependence moves routing; the
    other plain linears (indexer, PLE) were bit-equal without the block treatment and keep their stock call."""
    return name == "mlp.gate" or name.endswith(".mlp.gate")


def install(modules: Any) -> dict:
    """Swap every stock ``nn.QuantizedLinear`` among ``modules`` (an iterable of (name, module), e.g. a model's
    ``named_modules()``) to ``NaxRawLinear`` and the plain ``nn.Linear`` router (``mlp.gate``) to ``DenseBlockLinear``; lane linears and
    any subclass are left alone. Idempotent."""
    swapped = dense = 0
    for name, module in modules:
        if type(module) is nn.QuantizedLinear:
            _SWAPS.swap(module, NaxRawLinear)
            swapped += 1
        elif type(module) is nn.Linear and _is_router(name):
            _SWAPS.swap(module, DenseBlockLinear)
            dense += 1
    if swapped or dense:
        install_registry.touched("kernels.nax_raw")
    return {"nax_raw": swapped, "dense_block": dense}


def uninstall() -> None:
    """Put every swapped projection's own class back."""
    _SWAPS.restore()


install_registry.register("kernels.nax_raw", uninstall, active=_SWAPS.active)
