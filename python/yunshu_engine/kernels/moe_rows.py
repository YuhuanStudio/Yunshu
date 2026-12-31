# Upstream (derived): ml-explore/mlx-lm + Blaizzy/mlx-vlm (MIT) switch_layers / minimax_m3_vl / mistral_large4 routed-expert calls (the sort threshold is read from their source)
# Patches upstream symbols read via inspect.getsource (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Decode rows through one batched sparse-MoE block (generic layer; MODM MS-047 / MS-049).

The generic layer runs each decode row as its own upstream forward (``row_lockstep`` interleaves the rows as greenlets and
shares the dense and routed-expert *projections*). Everything between those projections of a sparse MoE block (router
softmax / top-k, activation, weighted sum, shared-expert add) stayed one tiny launch per row. Here a row that reaches a
sparse-MoE module parks at the module, and when every row has parked the module's own upstream call runs ONCE on the rows
stacked on the batch axis ``[R, 1, D]``:

- its dense and quantized projections take the one-row arithmetic through ``window_rows.window()`` (the row-exact qmv /
  one stock one-row call per row), the routed-expert gathers are the unsorted ``gather_qmm`` of the shared-gather probe, so
  every row's bits equal the one-row call;
- a router that is not a plain linear (GLM-5 / DeepSeek-V4 float32 gate with its own matmul) runs per row inside the call
  (``_RowLoopGate``: a stacked GEMM would not have the one-row GEMV bits), the rest of the block is batched;
- the routed-expert module sorts the routes of a call once they reach its own threshold (``do_sort = indices.size >= N``;
  64 in mlx-lm, 6 in minimax_m3_vl, 32 in mistral_large4), which is another gather kernel: the threshold is read from the
  module's own source and a group is cut at ``(N - 1) // top_k`` rows, so the batched call never sorts; a module whose
  threshold cannot be read is never stacked.

Only plain one-token rows park (the caller's lockstep refusals apply); a call the stacking cannot take (several positions,
an argument that is not one row, differing non-array arguments) is declined and counted, and runs its own stock call.
The modules are swapped to a subclass per instance (``blocks.owned.ClassSwaps``), never patched on the upstream class.
"""

from __future__ import annotations

import inspect
import logging
import re
from typing import Any

from ..blocks.owned import ClassSwaps, unbound_class
from . import install_registry

logger = logging.getLogger(__name__)

MAX_ROWS = 8
SORT_AT = 64  # SwitchGLU sorts the routes of a call once indices.size reaches this (upstream constant)
_SWAPS = ClassSwaps()
_CLASSES: dict[tuple[type, type], type] = {}
_ACTIVE = {"rows": 0}  # rows of the batched call being run (0: none)
STATS = {
    "calls": 0,
    "rows": 0,
    "stock": 0,
    "declined": 0,
    "fallback": 0,
}
_cell = None  # engagement cell, created on first use
_layer_moe_cell = None  # engagement cell for "layer_rows_moe", created on first use
_CELLS: dict[str, list[int]] = {}  # per-reason cells, created on first use


def switch_of(module: Any) -> Any:
    """The routed-expert module of a sparse-MoE block: ``switch_mlp`` (mlx-lm), or ``experts`` when that is a SwitchGLU / SwitchMLP (gpt-oss)."""
    sw = getattr(module, "switch_mlp", None)
    if sw is not None:
        return sw
    experts = getattr(module, "experts", None)
    if experts is not None and unbound_class(type(experts)).__name__ in (
        "SwitchGLU",
        "SwitchMLP",
    ):
        return experts
    return None


def router_of(module: Any) -> Any:
    """The router of a sparse-MoE block: ``gate`` (Qwen, Mixtral) or ``router`` (gpt-oss)."""
    for name in ("gate", "router"):
        router = getattr(module, name, None)
        if router is not None:
            return router
    return None


def top_k_of(module: Any) -> int | None:
    for obj in (module, router_of(module)):
        for name in ("top_k", "num_experts_per_tok"):
            value = getattr(obj, name, None)
            if isinstance(value, int) and value > 0:
                return value
    return None


_SORT_RE = re.compile(r"do_sort\s*=\s*\w+\.size\s*>=\s*(\d+)")
_THRESHOLDS: dict[tuple, tuple[int | None, bool]] = {}


def _class_threshold(cls: type) -> tuple[int | None, bool]:
    """The ``do_sort = x.size >= N`` constant in ``cls``'s own ``__call__`` chain and whether a source names it: ``(N, True)``;
    ``(SORT_AT, False)`` when no source can be read (a stand-in object); ``(None, False)`` when the source is readable but
    names no threshold. Read once per set of ``__call__`` functions the class chain owns (``inspect.getsource`` costs
    milliseconds: row_cap runs at every park), so the per-module subclasses ``blocks.owned`` swaps in share their upstream
    class's entry and a patched ``__call__`` is read again."""
    calls = tuple(vars(k).get("__call__") for k in cls.__mro__)
    hit = _THRESHOLDS.get(calls)
    if hit is not None:
        return hit
    found: int | None = None
    readable = False
    for klass in cls.__mro__:
        call = vars(klass).get("__call__")
        if call is None:
            continue
        try:
            src = inspect.getsource(call)
        except (OSError, TypeError):
            continue
        readable = True
        m = _SORT_RE.search(src)
        if m:
            found = int(m.group(1))
            break
    result = (
        (found, True) if found is not None else (None if readable else SORT_AT, False)
    )
    _THRESHOLDS[calls] = result
    return result


def sort_threshold(module: Any) -> int | None:
    """Routes at which the module's routed-expert call sorts (its own constant: the experts' ``switch_mlp`` first, then the
    block's own ``__call__``); None when it cannot be known."""
    sw = switch_of(module)
    # a wrapper that serves the experts from elsewhere (expert streaming's StreamedSwitch) runs the wrapped resident call
    # on slot ids with the same sort mode: the constant lives in the wrapped switch
    sw = getattr(sw, "inner", sw)
    for obj in (sw, module):
        if obj is None:
            continue
        # mlx-vlm 0.8.6 states it on the module (MiniMax: ``do_sort = indices.size >= self.sort_threshold``)
        own = getattr(obj, "sort_threshold", None)
        if type(own) is int and own > 0:
            return own
        thr, named = _class_threshold(type(obj))
        if named or thr != SORT_AT:
            return thr
    return SORT_AT


def row_cap(module: Any) -> int:
    """Rows one batched call may take: the module's own sort threshold bounds the routes of a call, so the stacked call
    takes the same (unsorted) gather kernel as the one-row call; unknown top-k or threshold: never stacked."""
    k = top_k_of(module)
    thr = sort_threshold(module)
    if k is None or thr is None:
        return 1
    return max(1, min(MAX_ROWS, (thr - 1) // k))


def _is_array(obj: Any) -> bool:
    return hasattr(obj, "shape") and hasattr(obj, "dtype")


def _walk(o: Any, leaves: list[Any]) -> Any:
    # module functions: a nested one that calls itself is a cycle that keeps the leaves (rows' arrays) alive
    if _is_array(o):
        leaves.append(o)
        return ("array",)
    if isinstance(o, (tuple, list)):
        return (type(o).__name__, tuple(_walk(v, leaves) for v in o))
    if isinstance(o, dict):
        return ("dict", tuple((k, _walk(v, leaves)) for k, v in sorted(o.items())))
    try:
        hash(o)
    except TypeError as exc:
        raise _UnstackableError from exc
    return ("value", o)


def _build(s: Any, it: Any) -> Any:
    tag = s[0]
    if tag == "array":
        return next(it)
    if tag == "value":
        return s[1]
    if tag == "dict":
        return {k: _build(v, it) for k, v in s[1]}
    items = [_build(v, it) for v in s[1]]
    return tuple(items) if tag == "tuple" else items


def flatten(obj: Any) -> tuple[list[Any], Any] | None:
    """Array leaves of an argument tree and its structure (arrays replaced by None); None when a non-array leaf is
    unhashable (it could not be compared between rows)."""
    leaves: list[Any] = []

    try:
        spec = _walk(obj, leaves)
    except _UnstackableError:
        return None
    return leaves, spec


class _UnstackableError(Exception):
    pass


def unflatten(spec: Any, leaves: list[Any]) -> Any:
    it = iter(leaves)

    return _build(spec, it)


def call_signature(args: tuple, kwargs: dict) -> tuple[Any, list[Any]] | str:
    """``(structure, array leaves)`` of one row's call when it can be stacked with other rows' calls, else the reason it cannot."""
    flat = flatten((args, kwargs))
    if flat is None:
        return "unhashable_argument"
    leaves, spec = flat
    if not leaves:
        return "no_array"
    x = leaves[0]
    if x.ndim < 2 or x.shape[1] != 1:
        return "not_one_position"
    for leaf in leaves:
        if leaf.ndim < 1 or leaf.shape[0] != 1:
            return "not_one_row"
    return spec, leaves


def _count_decline(reason: str) -> None:
    STATS["declined"] += 1
    from .. import engagement, fallbacks

    cell = _CELLS.get(reason)
    if cell is None:
        cell = _CELLS[reason] = engagement.cheap(f"moe_rows_declined_{reason}")
    cell[0] += 1
    fallbacks.record(
        f"moe_rows_{reason}",
        lambda: f"sparse-MoE call not stacked across rows: {reason}",
    )


def decline(reason: str) -> None:
    _count_decline(reason)


def run_stacked(module: Any, calls: list[tuple[Any, list[Any]]]) -> list[Any]:
    """The module's upstream call once over ``len(calls)`` rows (row ``i`` = ``calls[i]``: structure, array leaves);
    returns each row's result."""
    import mlx.core as mx

    from . import window_rows

    rows = len(calls)
    spec = calls[0][0]
    stacked = [
        mx.concatenate([c[1][j] for c in calls], axis=0)
        for j in range(len(calls[0][1]))
    ]
    args, kwargs = unflatten(spec, stacked)
    _ACTIVE["rows"] = rows
    try:
        with window_rows.window():
            out = type(module).stock_call(module, *args, **kwargs)
    finally:
        _ACTIVE["rows"] = 0
    flat = flatten(out)
    if flat is None or any(leaf.shape[0] != rows for leaf in flat[0]):
        return _per_row(module, calls)
    leaves, ospec = flat
    return [unflatten(ospec, [leaf[i : i + 1] for leaf in leaves]) for i in range(rows)]


def _per_row(module: Any, calls: list[tuple[Any, list[Any]]]) -> list[Any]:
    STATS["fallback"] += 1
    from .. import fallbacks

    fallbacks.record(
        "moe_rows_output_shape",
        lambda: (
            f"{type(module).__name__}: output is not one row per input row; run one stock call per row"
        ),
    )
    outs = []
    for spec, leaves in calls:
        args, kwargs = unflatten(spec, leaves)
        outs.append(type(module).stock_call(module, *args, **kwargs))
    return outs


def run_part(module: Any, calls: list[tuple[Any, list[Any]]]) -> list[Any]:
    """One group of parked rows (at most ``row_cap`` of them)."""
    global _cell
    if len(calls) == 1:
        STATS["stock"] += 1
        args, kwargs = unflatten(calls[0][0], calls[0][1])
        return [type(module).stock_call(module, *args, **kwargs)]
    if _cell is None:
        from .. import engagement

        _cell = engagement.cheap("moe_rows")
    _cell[0] += 1
    if not STATS["calls"]:
        logger.info(
            "moe_rows engaged: %d rows share one %s call",
            len(calls),
            type(module).__name__,
        )
    STATS["calls"] += 1
    STATS["rows"] += len(calls)
    return run_stacked(module, calls)


class _ParkMixin:
    """Subclass in front of a sparse-MoE module's own class: inside a lockstep row the call parks (``row_lockstep``)."""

    @classmethod
    def stock_call(cls, module: Any, *args: Any, **kwargs: Any) -> Any:
        return super().__call__(module, *args, **kwargs)  # type: ignore[misc]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        global _layer_moe_cell
        from . import row_lockstep

        got = row_lockstep.intercept_module(self, args, kwargs)
        if got is row_lockstep.NOT_PARKED:
            rows = row_lockstep._STACK["rows"]
            if not rows:
                return type(self).stock_call(self, *args, **kwargs)
            _ACTIVE["rows"] = (
                rows  # inside a stacked decoder-layer call (layer_rows): the rows are already on the batch axis
            )
            if _layer_moe_cell is None:
                from .. import engagement

                _layer_moe_cell = engagement.cheap("layer_rows_moe")
            _layer_moe_cell[0] += (
                1  # one sparse-MoE block run batched inside a stacked layer
            )
            try:
                return type(self).stock_call(self, *args, **kwargs)
            finally:
                _ACTIVE["rows"] = 0
        return got


class _RowLoopGate:
    """Subclass in front of a router that is not a plain linear: inside a stacked call it runs one row at a time."""

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        rows = _ACTIVE["rows"]
        base = super().__call__  # type: ignore[misc]
        if not rows or x.shape[0] != rows:
            return base(x, *args, **kwargs)
        import mlx.core as mx

        outs = []
        for r in range(rows):
            sl = [
                a[r : r + 1] if _is_array(a) and a.shape[:1] == (rows,) else a
                for a in args
            ]
            kw = {
                k: v[r : r + 1] if _is_array(v) and v.shape[:1] == (rows,) else v
                for k, v in kwargs.items()
            }
            outs.append(base(x[r : r + 1], *sl, **kw))
        if isinstance(outs[0], tuple):
            return tuple(
                mx.concatenate([o[i] for o in outs], axis=0)
                for i in range(len(outs[0]))
            )
        return mx.concatenate(outs, axis=0)


def is_sparse_moe(module: Any) -> bool:
    return (
        switch_of(module) is not None
        and router_of(module) is not None
        and top_k_of(module) is not None
    )


def _plain_linear(gate: Any) -> bool:
    import mlx.nn as nn

    return isinstance(gate, (nn.Linear, nn.QuantizedLinear))


def _swap(module: Any, mixin: type) -> bool:
    cls = type(module)
    if issubclass(cls, mixin):
        return False
    swapped = _CLASSES.get((cls, mixin))
    if swapped is None:
        swapped = _CLASSES[(cls, mixin)] = type(
            cls.__name__,
            (mixin, cls),
            {"__module__": cls.__module__, "__qualname__": cls.__qualname__},
        )
    _SWAPS.swap(module, swapped)
    install_registry.touched("kernels.moe_rows")
    return True


def install(language_model: Any) -> int:
    """Swap every sparse-MoE module of ``language_model`` (and its non-linear router) to the parking subclass; the number of
    MoE modules found. Idempotent."""
    n = 0
    for _, module in getattr(language_model, "named_modules", lambda: [])():
        if not is_sparse_moe(module):
            continue
        n += 1
        gate = router_of(module)
        if not _plain_linear(gate):
            _swap(gate, _RowLoopGate)
        _swap(module, _ParkMixin)
    return n


def uninstall() -> None:
    _SWAPS.restore()


install_registry.register("kernels.moe_rows", uninstall, active=_SWAPS.active)
