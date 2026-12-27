"""Decode rows through ONE decoder-layer call (generic layer; the layer-level park of ISSUES_1130 C12 / A5).

``row_lockstep`` runs every row's own upstream forward as a greenlet and shares the *projections*; everything between two
projections (norms, rope, gates, activations, residuals) still ran once per row, so a step's Python graph build grew ~4 ms per
row. Here a row that reaches a decoder layer parks at the layer, and when every row has parked the layer's own upstream call runs
ONCE with the rows stacked on the batch axis ``[R, 1, D]``:

- the layer's projections are one shared GEMV over the R rows (``row_lockstep`` stack mode: the row-exact qmv for quantized
  layers, ``rows_matmul`` for bf16), the norms / activations / residuals are the model's own elementwise ops over the
  stacked rows (row-independent), so every row's bits equal the one-row call;
- what is different per row (the row's cache, mask, the keys / values a shared-KV layer reads, its rope offset) travels as ``Rows``
  to the layer's bound attention block (``block.native_rows``): projections, norms and rope once, the row's own cache update and
  sdpa call once per row.

A layer takes this path only when its attention is a bound block with ``native_rows`` and the layer holds no sparse-MoE
module or router; any other layer keeps the per-projection lockstep (the call is declined and counted). The modules are
swapped to a subclass per instance (``blocks.owned.ClassSwaps``), never patched on the upstream class.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
from collections.abc import Iterator
from typing import Any

from .. import module_cache
from ..blocks.owned import ClassSwaps
from ..blocks.rows import Rows
from . import install_registry

logger = logging.getLogger(__name__)

MAX_ROWS = 8
ROW_ARGS = frozenset(
    {"mask", "cache", "shared_kv", "offset", "position_ids", "position_embeddings"}
)  # the arguments the bound attention splits per row
_SWAPS = ClassSwaps()
_CLASSES: dict[type, type] = {}
_SIGNATURES: dict[type, Any] = {}
_CAP = "_yunshu_row_cap"  # on the layer (``module_cache``)
STATS = {"calls": 0, "rows": 0, "stock": 0, "declined": 0}
_cell: Any = None
_CELLS: dict[str, list[int]] = {}  # per-reason cells, created on first use
_SUSPENDED = {"depth": 0}


def _stackable_layer(layer: Any) -> bool:
    """The layer's attention is a bound block that can run stacked, and the layer holds no sparse-MoE module or router."""
    from ..blocks.native import BlockedAttention
    from . import moe_rows

    attn = getattr(layer, "self_attn", None)
    if not isinstance(attn, BlockedAttention):
        return False
    block = attn._bound.attention(attn._index)
    if (
        block is None
        or not hasattr(block, "native_rows")
        or not getattr(block, "stackable", True)
    ):
        return False
    if not _takes_rows(block):
        return False
    inner = [m for _, m in layer.named_modules() if m is not layer]
    if any(hasattr(m, "router") and not moe_rows.is_sparse_moe(m) for m in inner):
        return False  # a router the batched MoE call does not cover (Gemma-4 26B Router / Experts)
    return all(moe_rows.row_cap(m) >= 2 for m in inner if moe_rows.is_sparse_moe(m))


def _takes_rows(block: Any) -> bool:
    """The block's stacked call can be built and its rotary takes one offset per row. A module called with more than the
    block passes (HunYuan's shared KV states) has no staged form, and a rotary that reads its offset as one number
    (InternLM3's dynamic NTK) cannot turn a vector of them: both keep one call per row."""
    from ..blocks.attn_plain import PlainGQA
    from ..blocks.attn_qk_norm import QKNormGQA
    from ..blocks.attn_stages import StagedGQA, staged_for

    if not isinstance(block, (StagedGQA, PlainGQA, QKNormGQA)):
        return True
    try:
        staged = block if isinstance(block, StagedGQA) else staged_for(block)
    except ValueError:
        return False
    return staged.rope is None or staged.mrope or _rope_takes_rows(staged)


def _rope_takes_rows(staged: Any) -> bool:
    """Two rows turned in one call equal each row turned alone; the second offset is past the rotary's trained length,
    where a length-dependent base differs from row to row."""
    import mlx.core as mx

    offsets = [
        0,
        int(getattr(staged.rope, "max_position_embeddings", 0) or 0) + 5,
    ]
    # its own key: the sampler's random state is left alone
    x = mx.random.normal((2, 1, 1, staged.head_dim), key=mx.random.key(0))
    try:
        together = staged._rope(x, mx.array(offsets), None)
        alone = mx.concatenate(
            [staged._rope(x[i : i + 1], o, None) for i, o in enumerate(offsets)]
        )
        return bool(mx.allclose(together, alone, atol=1e-4).item())
    except (TypeError, ValueError):
        return False


@contextlib.contextmanager
def suspended() -> Iterator[None]:
    """Scope in which no decoder layer parks: rows carrying a per-row LoRA adapter select it whenever their own forward runs (``generic.row_adapter``),
    which a layer run once for all rows on the scheduler's side cannot do, so those calls keep the per-projection lockstep."""
    _SUSPENDED["depth"] += 1
    try:
        yield
    finally:
        _SUSPENDED["depth"] -= 1


def is_suspended() -> bool:
    return bool(_SUSPENDED["depth"])


def row_cap(layer: Any) -> int:
    """Rows one stacked call of ``layer`` may take: ``MAX_ROWS``, or fewer when a sparse-MoE module inside bounds them (its sort threshold)."""
    cap = module_cache.get(layer, _CAP)
    if cap is None:
        from . import moe_rows

        caps = [
            moe_rows.row_cap(m)
            for _, m in layer.named_modules()
            if m is not layer and moe_rows.is_sparse_moe(m)
        ]
        cap = module_cache.put(layer, _CAP, min([MAX_ROWS, *caps]))
    return int(cap)


def _signature(cls: type) -> Any:
    got = _SIGNATURES.get(cls)
    if got is None:
        stock = (
            next(c for c in cls.__mro__ if not issubclass(c, _LayerPark))
            if issubclass(cls, _LayerPark)
            else cls
        )
        try:
            sig = inspect.signature(stock.__call__)
            names = [n for n in sig.parameters][1:]
            plain = all(
                p.kind
                in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
                for n, p in sig.parameters.items()
                if n != "self"
            )
        except (TypeError, ValueError):
            sig, names, plain = None, [], False
        got = _SIGNATURES[cls] = (sig, names, plain)
    return got


def _decline(reason: str) -> str:
    STATS["declined"] += 1
    from .. import engagement, fallbacks

    cell = _CELLS.get(reason)
    if cell is None:
        cell = _CELLS[reason] = engagement.cheap(f"layer_rows_declined_{reason}")
    cell[0] += 1
    fallbacks.record(
        f"layer_rows_{reason}",
        lambda: f"decoder layer not stacked across rows: {reason}",
    )
    return reason


def call_signature(layer: Any, args: tuple, kwargs: dict) -> Any:
    """``(structure, stacked array leaves, per-row arguments, argument names)`` of one row's layer call, or the reason it cannot stack."""
    from . import moe_rows

    sig, names, plain = _signature(type(layer))
    if sig is None or not plain:
        return _decline("signature")
    try:
        bound = sig.bind(layer, *args, **kwargs).arguments
    except TypeError:
        return _decline("signature")
    bound.pop("self", None)
    rowargs = {k: bound.pop(k) for k in list(bound) if k in ROW_ARGS}
    if "cache" not in rowargs:
        return _decline("no_cache")
    # a cache of several parts is used by the layer itself (``cache[0]`` a recurrent state, ``cache[1]`` the K/V:
    # Falcon-H1), and only the attention block knows how to take one row's cache out of ``Rows``
    if isinstance(rowargs["cache"], (list, tuple)) or hasattr(
        rowargs["cache"], "caches"
    ):
        return _decline("composite_cache")
    flat = moe_rows.flatten(bound)
    if flat is None:
        return _decline("unhashable_argument")
    leaves, spec = flat
    if not leaves:
        return _decline("no_array")
    h = leaves[0]
    if h.ndim < 3 or h.shape[1] != 1:
        return _decline("not_one_position")
    if any(leaf.ndim < 1 or leaf.shape[0] != 1 for leaf in leaves):
        return _decline("not_one_row")
    return spec, leaves, rowargs


def run_part(layer: Any, calls: list[tuple[Any, list[Any], dict]]) -> list[Any]:
    """The layer's own upstream call once over ``len(calls)`` rows; returns each row's result in the layer's own return shape."""
    import mlx.core as mx

    from . import moe_rows, row_lockstep, window_rows

    global _cell
    cls = type(layer)
    rows = len(calls)
    if rows == 1:
        STATS["stock"] += 1
        spec, leaves, rowargs = calls[0]
        return [
            cls.stock_call(layer, **{**moe_rows.unflatten(spec, leaves), **rowargs})
        ]
    if _cell is None:
        from .. import engagement

        _cell = engagement.cheap("layer_rows")
        logger.info(
            "generic layer: decoder layers run stacked (%d rows in one call)", rows
        )
    _cell[0] += 1
    STATS["calls"] += 1
    STATS["rows"] += rows
    spec = calls[0][0]
    stacked = [
        mx.concatenate([c[1][j] for c in calls], axis=0)
        for j in range(len(calls[0][1]))
    ]
    arguments = moe_rows.unflatten(spec, stacked)
    for name in calls[0][2]:
        arguments[name] = Rows([c[2][name] for c in calls])
    with window_rows.window(), row_lockstep.stack_rows(rows):
        out = cls.stock_call(layer, **arguments)
    return [_row_of(out, i) for i in range(rows)]


def _row_of(out: Any, i: int) -> Any:
    if isinstance(out, Rows):
        return out.items[i]
    if isinstance(out, (tuple, list)):
        return type(out)(_row_of(o, i) for o in out)
    if (
        hasattr(out, "shape")
        and hasattr(out, "dtype")
        and out.ndim
        and out.shape[0] > 1
    ):
        return out[i : i + 1]
    return out


class _LayerPark:
    """Subclass in front of a decoder layer's own class: inside a lockstep row the call parks at the layer (``row_lockstep``)."""

    _yunshu_layer_rows = True

    @classmethod
    def stock_call(cls, module: Any, *args: Any, **kwargs: Any) -> Any:
        return super().__call__(module, *args, **kwargs)  # type: ignore[misc]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from . import row_lockstep

        got = row_lockstep.intercept_layer(self, args, kwargs)
        if got is row_lockstep.NOT_PARKED:
            return type(self).stock_call(self, *args, **kwargs)
        return got


def _swap(module: Any) -> bool:
    cls = type(module)
    if issubclass(cls, _LayerPark):
        return False
    swapped = _CLASSES.get(cls)
    if swapped is None:
        swapped = _CLASSES[cls] = type(
            cls.__name__,
            (_LayerPark, cls),
            {"__module__": cls.__module__, "__qualname__": cls.__qualname__},
        )
    _SWAPS.swap(module, swapped)
    install_registry.touched("kernels.layer_rows")
    return True


def install(language_model: Any) -> int:
    """Swap every stackable decoder layer of ``language_model`` to the parking subclass; the number swapped. Idempotent."""
    from ..blocks.decoder import decoder_layers

    n = 0
    for layer in decoder_layers(language_model):
        if _stackable_layer(layer) and _swap(layer):
            n += 1
    return n


def uninstall() -> None:
    _SWAPS.restore()


install_registry.register("kernels.layer_rows", uninstall, active=_SWAPS.active)
