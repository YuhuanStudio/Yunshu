"""Armed lane-kernel state: the stock-rows threshold and the group-sum policy, read through one place.

``Arming`` is the state the lane projections and their consumers read: ``stock_rows`` (0 = off; calls above it run the
stock prefill path), ``sum_policy`` (the loaded model qualifies for group-sum reuse) and ``sum_reuse`` (reuse is on for
this round). The loaded model's values are installed here (``install`` and the setters); ``scoped`` overrides fields for the
current context and restores them on exit, also when the body raises.
The accessors are the hot path (a call per projection): no allocation when nothing is scoped.

Design: docs/research/modv2/ROUTE_TABLE.md (R4). Step B: the writers install here too; ``blocks.linear`` keeps no armed state.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator
from dataclasses import dataclass, replace

from . import scope

FIELDS = ("stock_rows", "sum_policy", "sum_reuse")


@dataclass(frozen=True)
class Arming:
    stock_rows: int = 0
    sum_policy: bool = False
    sum_reuse: bool = False


_state = Arming()  # the loaded model's values (one process-level value; ``scoped`` overrides it per context)
_scope: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "lane_arming_scope", default=None
)

SUM_REUSE_MIN_IDS = 32768  # prompts of at least this many ids reuse the group sums (long-context lane identity)


def install(**fields: int | bool) -> None:
    """Set the loaded model's values (load time, or a request's context length for ``sum_reuse``)."""
    global _state
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise TypeError(f"unknown arming field(s) {sorted(unknown)}; known: {FIELDS}")
    write_module = True
    for key, value in fields.items():  # inside a family scope the value is that family's (kernels/scope.py)
        write_module = scope.put(f"arming_{key}", value) and write_module
    if write_module:
        _state = replace(_state, **fields)
        scope.refresh()


def reset() -> None:
    """Back to nothing armed (tests; a model unload)."""
    global _state
    _state = Arming()
    scope.refresh()


def set_stock_rows(rows: int) -> None:
    install(stock_rows=max(0, int(rows)))


def configure_sum_policy(qualified: bool) -> None:
    """The loaded model qualifies (or not) for group-sum reuse; reuse itself is decided per request."""
    install(sum_policy=bool(qualified), sum_reuse=False)


def set_sum_context(ids) -> None:
    """A request's full prompt: group-sum reuse is on when the model qualifies and the prompt is long."""
    install(
        sum_reuse=bool(
            sum_policy() and ids is not None and len(ids) >= SUM_REUSE_MIN_IDS
        )
    )


def _base() -> Arming:
    return Arming(
        **{f: scope.flag(f"arming_{f}", getattr(Arming(), f), getattr(_state, f)) for f in FIELDS}
    )


def current() -> Arming:
    base = _base()
    over = _scope.get()
    return replace(base, **over) if over else base


def _stock_rows_slow() -> int:
    over = _scope.get()
    if over is not None and "stock_rows" in over:
        return over["stock_rows"]
    return scope.flag("arming_stock_rows", 0, _state.stock_rows)


def _sum_policy_slow() -> bool:
    over = _scope.get()
    if over is not None and "sum_policy" in over:
        return over["sum_policy"]
    return scope.flag("arming_sum_policy", False, _state.sum_policy)


def _sum_reuse_slow() -> bool:
    over = _scope.get()
    if over is not None and "sum_reuse" in over:
        return over["sum_reuse"]
    return scope.flag("arming_sum_reuse", False, _state.sum_reuse)


def stock_rows() -> int:
    got = scope.frame_value("arming_stock_rows")
    return _stock_rows_slow() if got is scope.MISS else got


def sum_policy() -> bool:
    got = scope.frame_value("arming_sum_policy")
    return _sum_policy_slow() if got is scope.MISS else got


def sum_reuse() -> bool:
    got = scope.frame_value("arming_sum_reuse")
    return _sum_reuse_slow() if got is scope.MISS else got


scope.register("arming_stock_rows", _stock_rows_slow)
scope.register("arming_sum_policy", _sum_policy_slow)
scope.register("arming_sum_reuse", _sum_reuse_slow)


@contextlib.contextmanager
def scoped(**fields: int | bool) -> Iterator[Arming]:
    """Override ``fields`` for the current context; nested scopes stack, the previous values return on exit."""
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise TypeError(f"unknown arming field(s) {sorted(unknown)}; known: {FIELDS}")
    merged = {**(_scope.get() or {}), **fields}
    token = _scope.set(merged)
    scope.refresh()
    try:
        yield current()
    finally:
        _scope.reset(token)
        scope.refresh()
