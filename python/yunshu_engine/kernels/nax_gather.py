# Upstream (derived): ml-explore/mlx (MIT), quantized_nax.h affine_gather_qmm_rhs_nax @ v0.32.3
"""Split-invariant NAX expert gather (``gather_qmm`` over expert-sorted rows) with one fixed tile per bank shape.

MLX 0.32.3's ``affine_gather_qmm_rhs_nax``: rows sorted by expert, each expert's rows cut into BM-row tiles that never
mix experts, K walked in BK steps with the same tensor-op fragments and float accumulation. A row's bits depend on the
template arguments (BM, BN, BK, WM, WN, bits, group) and not on the row count; the stock call's row-count dependence is
MLX's host-side choice of those arguments (and of non-NAX paths) per M. Here the kernel body is text-extracted from the
installed header and instantiated with one tile chosen from the bank's shape, so a row's bits never depend on how many
rows share the call. ``align_N`` / ``align_K`` are function constants in the header; the extracted body gets literals.
Unsupported installs / shapes keep ``mx.gather_qmm``.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
from functools import cache
from pathlib import Path
from typing import Any

import mlx.core as mx

from ..blocks.owned import ClassSwaps
from . import install_registry, nax_prefill, select

_SWAPS = ClassSwaps()  # the expert projections this module swapped, for ``uninstall``

BK = 64
BITS = (2, 3, 4, 5, 6, 8)
GROUPS = (32, 64, 128)
# the tile (BM, BN, WM, WN) of a bank shape: chosen by a correctness-checked sweep, never a function of the row count
DEFAULT_TILE = (32, 64, 2, 2)


def tile_for(n: int, k: int, bits: int, group: int) -> tuple[int, int, int, int]:
    return DEFAULT_TILE


def stock_is_fixed(rows: int, experts: int) -> bool:
    """MLX's expert-sorted gather runs its tiled NAX kernel (BM=32 below 64 rows per expert, the same tile as here) from
    4 rows per expert up; below that it walks rows with the vector kernel, whose bits differ per row count."""
    return rows >= 4 * experts


def _rule(
    shape: tuple, dtype: Any, quant: Any, device: frozenset, **extra: Any
) -> str | None:
    (rows, k, n), (bits, group) = shape, quant
    if "nax" not in device:
        return "no-nax"
    if rows <= 0:
        return "rows"
    if bits not in BITS:
        return "bits"
    if group not in GROUPS:
        return "group"
    if k % BK or k % group:
        return "k-tile"
    if n % 8:
        return "n-width"
    return None


select.register("nax.gather", "tile", _rule)


def eligible(rows: int, k: int, n: int, bits: int, group: int) -> bool:
    return select.accepts(
        "nax.gather",
        "tile",
        (rows, k, n),
        None,
        (bits, group),
        nax_prefill.device_caps(),
    )


@cache
def kernel_body() -> str:
    """The body of ``affine_gather_qmm_rhs_nax`` from the installed MLX header, ready to run as a ``metal_kernel`` source.

    The function's parameters become the kernel's named inputs (x, w, scales, biases, offsets) and output (y); the four
    ints come from ``dims``; the built-ins are bound by name; ``align_N`` / ``align_K`` become the ALIGN_N / ALIGN_K
    template flags (compile-time bools)."""
    header = nax_prefill.header()
    name = "[[kernel]] void affine_gather_qmm_rhs_nax("
    start = header.index(name)
    opening = header.index(
        "{",
        header.index(
            ")", header.index("simd_lane_id [[thread_index_in_simdgroup]]", start)
        ),
    )
    depth, end = 1, opening + 1
    while depth:
        depth += (header[end] == "{") - (header[end] == "}")
        end += 1
    body = header[opening + 1 : end - 1]
    body = re.sub(r"\balign_N\b", "ALIGN_N", body)
    body = re.sub(r"\balign_K\b", "ALIGN_K", body)
    prologue = (
        "  const int M = dims[0];\n  const int N = dims[1];\n  const int K = dims[2];\n  const int num_groups = dims[3];\n"
        "  uint3 tid = threadgroup_position_in_grid;\n"
        "  uint simd_group_id = simdgroup_index_in_threadgroup;\n"
        "  uint simd_lane_id = thread_index_in_simdgroup;\n"
    )
    return prologue + body


@cache
def kernel_header() -> str:
    """The installed header plus a ``constant``-address-space overload of ``schedule_row_tile``.

    ``metal_kernel`` passes inputs of fewer than 8 elements in the constant address space; a bank with fewer than 8
    experts then hands ``offsets`` to a function that takes a ``device`` pointer (MLX main added that helper)."""
    header = nax_prefill.header()
    # utils.h is prepended by metal_kernel itself, so the helper is read from the installed copy
    root = Path(str(importlib.metadata.distribution("mlx").locate_file("mlx/include")))
    utils = (root / "mlx/backend/metal/kernels/utils.h").read_text()
    at = utils.find("METAL_FUNC bool schedule_row_tile(")
    if at < 0:
        return header
    start = utils.rfind("template <int BM>", 0, at)
    opening = utils.index("{", at)
    depth, end = 1, opening + 1
    while depth:
        depth += (utils[end] == "{") - (utils[end] == "}")
        end += 1
    old = "const device int32_t* offsets"
    text = utils[start:end]
    if old not in text:
        raise RuntimeError("unsupported installed MLX schedule_row_tile signature")
    return header + "\n" + text.replace(old, "const constant int32_t* offsets") + "\n"


@cache
def compiled(
    bits: int, group: int, tile: tuple[int, int, int, int], align_n: bool, align_k: bool
) -> Any:
    bm, bn, wm, wn = tile
    header = kernel_header()
    body = kernel_body()
    name = (
        "nax_gather_"
        + hashlib.sha256(
            (header + body + str((bits, group, tile, align_n, align_k))).encode()
        ).hexdigest()[:16]
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "w", "scales", "biases", "offsets", "dims"],
        output_names=["y"],
        header=header,
        source=body,
    )


def offsets_of(indices: mx.array, experts: int) -> mx.array:
    """First row of every expert in ``indices`` (ascending expert ids, one per row): int32 [experts]."""
    return (
        (
            indices.reshape(1, -1)
            < mx.arange(experts, dtype=indices.dtype).reshape(-1, 1)
        )
        .sum(axis=1)
        .astype(mx.int32)
    )


def gather(
    x: mx.array,
    indices: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    group: int,
    tile: tuple[int, int, int, int] | None = None,
) -> mx.array:
    """``x`` [P, K] bf16 (row p belongs to expert ``indices[p]``, ascending) times that expert's transposed quantized
    weight [E, N, K]: [P, N] bf16. One tile per shape (``tile_for``), whatever P."""
    rows, k = x.shape
    experts, n = int(weight.shape[0]), int(weight.shape[1])
    bm, bn, wm, wn = tile or tile_for(n, k, bits, group)
    kernel = compiled(bits, group, (bm, bn, wm, wn), n % bn == 0, k % BK == 0)
    dims = mx.array([rows, n, k, experts], dtype=mx.int32)
    tiles = (
        rows // bm + experts
        # an upper bound of the row tiles (an expert may add one partial tile); surplus return
    )
    out: mx.array = kernel(
        inputs=[x, weight, scales, biases, offsets_of(indices, experts), dims],
        template=[
            ("T", mx.bfloat16),
            ("bits", bits),
            ("group_size", group),
            ("BM", bm),
            ("BN", bn),
            ("BK", BK),
            ("WM", wm),
            ("WN", wn),
            ("transpose", True),
            ("ALIGN_N", n % bn == 0),
            ("ALIGN_K", k % BK == 0),
        ],
        grid=(-(-n // bn) * 32, tiles * wn, wm),
        threadgroup=(32, wn, wm),
        output_shapes=[(rows, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


_SWAPPED: dict[type, type] = {}
CALLS = {
    "fixed": 0,
    "stock": 0,
}  # engagement: fixed-tile gathers run vs calls that fell back to the base


def _swapped_class(base: type) -> type:
    if base not in _SWAPPED:

        def __call__(self, x, indices, sorted_indices=False):  # noqa: N807
            from . import gdn_prefill

            if not (
                sorted_indices
                and gdn_prefill.split_projection()
                and getattr(self, "mode", "affine") == "affine"
                and self.get("biases") is not None
            ):
                CALLS["stock"] += 1
                return base.__call__(self, x, indices, sorted_indices)
            bits, group = int(self.bits), int(self.group_size)
            k, n = int(self.scales.shape[2]) * group, int(self.weight.shape[1])
            rows = int(indices.size)
            if (
                stock_is_fixed(rows, int(self.weight.shape[0]))
                or not eligible(rows, k, n, bits, group)
                or x.shape[-1] != k
            ):
                CALLS["stock"] += 1
                return base.__call__(self, x, indices, sorted_indices)
            CALLS["fixed"] += 1
            dtype = x.dtype
            xs = x.reshape(-1, k)
            if xs.dtype != mx.bfloat16:
                xs = xs.astype(mx.bfloat16)
            y = gather(
                xs,
                indices.reshape(-1),
                self.weight,
                self.scales,
                self.biases,
                bits=bits,
                group=group,
            )
            y = y.reshape(*x.shape[:-1], n).astype(dtype)
            if "bias" in self:
                y = y + mx.expand_dims(self["bias"][indices], -2)
            return y

        _SWAPPED[base] = type(
            "NaxGather" + base.__name__, (base,), {"__call__": __call__}
        )
    return _SWAPPED[base]


def install(modules: Any) -> dict:
    """Swap every ``QuantizedSwitchLinear`` (mlx_lm or mlx_vlm) among ``modules`` to a subclass whose expert-sorted
    calls inside split-invariant PREFILL math run the fixed-tile NAX gather. Idempotent."""
    swapped = 0
    for _, module in modules:
        base = type(module)
        if base.__name__ == "QuantizedSwitchLinear":
            _SWAPS.swap(module, _swapped_class(base))
            swapped += 1
    if swapped:
        install_registry.touched("kernels.nax_gather")
    return {"nax_gather": swapped}


def uninstall() -> None:
    """Put every swapped expert projection's own class back."""
    _SWAPS.restore()


install_registry.register("kernels.nax_gather", uninstall, active=_SWAPS.active)
