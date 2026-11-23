# Patches upstream mlx-vlm symbols (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Split-invariant prefill, the non-projection ops of the generic MoE families (glm5_next, deepseek_v4).

Spans of 64 or more prompt rows (every non-final span of the 64-aligned plan) must give a row the bits of a full chunk.
MLX / mlx-vlm choose an arithmetic from the call's row count in two more places than the projections:

* the routed-expert gather: MLX's expert-sorted gather runs its tiled kernel from 4 rows per expert up and walks rows
  with the vector kernel below that (``GatherQMM::eval_gpu``: ``B / E >= 4``). ``PaddedSwitchGLU`` repeats a short span's
  tokens (and their routes, weights, shared output and residual) until the call has ``4 * E`` routed pairs, so every
  span takes the tiled kernel; repeated pairs use experts the span already routes to (no extra expert reads) and the
  extra rows are sliced off.
* ``tiled_linear`` (the fp32 MoE gate, the hyper-connection mix and head): 256-row tiles above 256 rows, one call of
  the span's own row count below. ``padded_tiled_linear`` pads a 64..255-row span to one 256-row tile, the call a longer
  span makes for each of its tiles.

Both act only inside a prefill scope on spans of at least ``MIN_ROWS`` rows; everything else is the upstream call.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import mlx.core as mx

from .gdn_prefill import split_projection
from .patching import PatchSet

_PATCHES = PatchSet()

logger = logging.getLogger(__name__)

MIN_ROWS = 64  # the smallest non-final span of the 64-aligned plan; shorter spans are prompt tails (never reused across prompts)
TILE = 256  # mlx_vlm.models.linear.tiled_linear's row tile
CALLS = {"switch_padded": 0, "switch_direct": 0, "tile_padded": 0, "tile_direct": 0}


def _note(kind: str, rows: int) -> None:
    CALLS[kind] += 1
    if CALLS[kind] == 1:
        logger.info("split prefill ops engaged: first %s call, %d rows", kind, rows)


def tokens_needed(experts: int, topk: int) -> int:
    """The token count whose routed pairs reach 4 per expert (the stock tiled-kernel threshold)."""
    return -(-4 * experts // topk)


def _take(value: Any, idx: mx.array) -> Any:
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        return type(value)(_take(v, idx) for v in value)
    return value[:, idx]


def _switch_class(base: type) -> type:
    def __call__(self, x, indices, weights=None, shared=None, residual=None):  # noqa: N807
        if not (
            split_projection()
            and x.ndim == 3
            and int(x.shape[0]) == 1
            and int(x.shape[1]) >= MIN_ROWS
        ):
            return base.__call__(self, x, indices, weights, shared, residual=residual)
        rows = int(x.shape[1])
        experts = max(
            int(self.gate_proj.weight.shape[0]), int(getattr(self, "_split_experts", 0))
        )
        need = tokens_needed(experts, int(indices.shape[-1]))
        if rows >= need:
            _note("switch_direct", rows)
            return base.__call__(self, x, indices, weights, shared, residual=residual)
        _note("switch_padded", rows)
        idx = mx.arange(need, dtype=mx.int32) % rows
        out = base.__call__(
            self,
            _take(x, idx),
            _take(indices, idx),
            _take(weights, idx),
            _take(shared, idx),
            residual=_take(residual, idx),
        )
        return out[:, :rows]

    return type("Padded" + base.__name__, (base,), {"__call__": __call__})


def install_switch(modules: Any, experts: int = 0) -> int:
    """Swap every ``SwitchGLU`` among ``modules`` (names and modules; a streamed model's inner switch is reached through
    its ``switch_mlp.inner``) to the padded class. ``experts``: the model's routed expert count (a streamed arena bank is
    smaller than it, and the threshold must hold for both). Returns the number swapped."""
    from mlx_vlm.models.switch_layers import SwitchGLU

    swapped = 0
    padded = _switch_class(SwitchGLU)
    for _, module in modules:
        inner = getattr(getattr(module, "switch_mlp", None), "inner", None)
        for candidate in (module, inner):
            if candidate is not None and type(candidate) is SwitchGLU:
                candidate.__class__ = padded
                candidate._split_experts = experts
                swapped += 1
    return swapped


def _padded_tiled_linear(original: Any) -> Any:
    def tiled_linear(module, x):
        if not (split_projection() and x.ndim == 3 and int(x.shape[1]) >= MIN_ROWS):
            return original(module, x)
        rows = int(x.shape[1])
        if rows >= TILE:
            _note("tile_direct", rows)
            return original(module, x)
        _note("tile_padded", rows)
        padded = mx.pad(x, [(0, 0), (0, TILE - rows), (0, 0)])
        return original(module, padded)[:, :rows]

    tiled_linear._yunshu_split_ops = True  # type: ignore[attr-defined]
    return tiled_linear


def install_tiles() -> int:
    """Replace the ``tiled_linear`` name in every loaded mlx-vlm model module (they bind it at import) by the padding
    wrapper. Idempotent; returns the number of module references replaced."""
    from mlx_vlm.models import linear as upstream

    original = upstream.tiled_linear
    if getattr(original, "_yunshu_split_ops", False):
        return 0
    wrapper = _padded_tiled_linear(original)
    replaced = 0
    for name, module in list(sys.modules.items()):
        if not name.startswith("mlx_vlm.models.") or module is None:
            continue
        if getattr(module, "tiled_linear", None) is original:
            _PATCHES.setattr(module, "tiled_linear", wrapper)
            replaced += 1
    _PATCHES.setattr(upstream, "tiled_linear", wrapper)
    return replaced


def uninstall_tiles() -> None:
    """Put back every ``tiled_linear`` binding ``install_tiles`` replaced."""
    _PATCHES.restore()


def _padded_multilinear_class(base: type) -> type:
    """A ``MultiLinear`` (the MLA ``embed_q`` / ``unembed_out`` per-head matmul) whose call, in a split prefill body, takes
    at least ``TILE`` rows on the row axis (-2): a shorter span is zero-padded to ``TILE`` rows and cut back. A prefix-cache
    hit re-expands the whole latent in one call while a cold prefill expanded it piece by piece (the last piece short), and the
    quantized matmul's bits depend on the row count below the tile; at ``TILE`` rows or more they do not (the same rule as
    ``tiled_linear`` above)."""

    def __call__(self: Any, x: Any, transpose: bool = True) -> Any:
        if not split_projection() or x.ndim < 3:
            return base.__call__(self, x, transpose)
        rows = int(x.shape[-2])
        if rows >= TILE:
            _note("tile_direct", rows)
            return base.__call__(self, x, transpose)
        _note("tile_padded", rows)
        pad = [(0, 0)] * (x.ndim - 2) + [(0, TILE - rows), (0, 0)]
        return base.__call__(self, mx.pad(x, pad), transpose)[..., :rows, :]

    return type("Padded" + base.__name__, (base,), {"__call__": __call__})


def install_mla_rows(modules: Any) -> int:
    """Swap the ``embed_q`` / ``unembed_out`` of every module that has both (MLA attention, found by structure) to the
    padded class. Idempotent; returns the number of projections swapped."""
    swapped = 0
    made: dict[type, type] = {}
    for _, module in modules:
        if not (hasattr(module, "embed_q") and hasattr(module, "unembed_out")):
            continue
        for name in ("embed_q", "unembed_out"):
            proj = getattr(module, name)
            if type(proj).__name__.startswith("Padded"):
                continue
            base = type(proj)
            if base not in made:
                made[base] = _padded_multilinear_class(base)
            proj.__class__ = made[base]
            swapped += 1
    return swapped
