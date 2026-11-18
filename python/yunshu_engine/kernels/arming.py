"""Armed lane-kernel state: the stock-rows threshold and the group-sum policy, read through one place.

``Arming`` is the state the lane projections and their consumers read: ``stock_rows`` (0 = off; calls above it run the
stock prefill path), ``sum_policy`` (the loaded model qualifies for group-sum reuse) and ``sum_reuse`` (reuse is on for
this round). The loaded model's values come from a base provider (``blocks.linear`` registers one that reads its
module state); ``scoped`` overrides fields for the current context and restores them on exit, also when the body raises.
The accessors are the hot path (a call per projection): no allocation when nothing is scoped.

Design: docs/research/modv2/ROUTE_TABLE.md (R4). Step A: readers go through here; writers still set the base state.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

FIELDS = ("stock_rows", "sum_policy", "sum_reuse")


@dataclass(frozen=True)
class Arming:
    stock_rows: int = 0
    sum_policy: bool = False
    sum_reuse: bool = False


_base: Callable[[], Arming] = Arming
_scope: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "lane_arming_scope", default=None
)


def install_base(provider: Callable[[], Arming]) -> None:
    """Register where the loaded model's values live (``blocks.linear`` does this at import)."""
    global _base
    _base = provider


def current() -> Arming:
    base = _base()
    over = _scope.get()
    return replace(base, **over) if over else base


def stock_rows() -> int:
    over = _scope.get()
    if over is not None and "stock_rows" in over:
        return over["stock_rows"]
    return _base().stock_rows


def sum_policy() -> bool:
    over = _scope.get()
    if over is not None and "sum_policy" in over:
        return over["sum_policy"]
    return _base().sum_policy


def sum_reuse() -> bool:
    over = _scope.get()
    if over is not None and "sum_reuse" in over:
        return over["sum_reuse"]
    return _base().sum_reuse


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
