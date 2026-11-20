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
from typing import Any, cast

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
    for (
        key,
        value,
    ) in (
        fields.items()
    ):  # inside a family scope the value is that family's (kernels/scope.py)
        write_module = scope.put(f"arming_{key}", value) and write_module
    if write_module:
        _state = replace(_state, **cast(dict[str, Any], fields))


def reset() -> None:
    """Back to nothing armed (tests; a model unload)."""
    global _state
    _state = Arming()


def set_stock_rows(rows: int) -> None:
    install(stock_rows=max(0, int(rows)))


def configure_sum_policy(qualified: bool) -> None:
    """The loaded model qualifies (or not) for group-sum reuse; reuse itself is decided per request."""
    install(sum_policy=bool(qualified), sum_reuse=False)


def _bind(field: str) -> None:
    def put(value, _f=field):
        global _state
        _state = replace(_state, **{_f: value})

    def get(_f: str = field) -> Any:
        return getattr(_state, _f)

    scope.bind(
        f"arming_{field}",
        get,
        put,
        getattr(Arming(), field),
    )


for _field in FIELDS:
    _bind(_field)


def set_sum_context(ids) -> None:
    """A request's full prompt: group-sum reuse is on when the model qualifies and the prompt is long."""
    install(
        sum_reuse=bool(
            _state.sum_policy and ids is not None and len(ids) >= SUM_REUSE_MIN_IDS
        )
    )


def current() -> Arming:
    base = _state
    over = _scope.get()
    return replace(base, **over) if over else base


def stock_rows() -> int:
    over = _scope.get()
    if over is not None and "stock_rows" in over:
        return cast(int, over["stock_rows"])
    return _state.stock_rows


def sum_policy() -> bool:
    over = _scope.get()
    if over is not None and "sum_policy" in over:
        return cast(bool, over["sum_policy"])
    return _state.sum_policy


def sum_reuse() -> bool:
    over = _scope.get()
    if over is not None and "sum_reuse" in over:
        return cast(bool, over["sum_reuse"])
    return _state.sum_reuse


@contextlib.contextmanager
def scoped(**fields: int | bool) -> Iterator[Arming]:
    """Override ``fields`` for the current context; nested scopes stack, the previous values return on exit."""
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise TypeError(f"unknown arming field(s) {sorted(unknown)}; known: {FIELDS}")
    merged = {**(_scope.get() or {}), **fields}
    token = _scope.set(merged)
    try:
        yield current()
    finally:
        _scope.reset(token)
