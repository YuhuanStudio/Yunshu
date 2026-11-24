"""What the engine package needs from whatever front end hosts it, without importing one.

The gateway (or any other host) registers its Prometheus sink, the live engine / model-manager getters and the request
aggregator here at import; the engine reads them through these functions and gets a no-op / empty answer when no host
registered (a CLI-only or test process). ``tests/unit/test_import_direction.py`` pins that ``yunshu_engine`` imports no
front-end package.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_metrics: Callable[[], Any] | None = None
_engines: list[tuple[Callable[[], Any], Callable[[], Any]]] = []
_aggregator: Callable[[], Any] | None = None


class _NullMetrics:
    """The sink used when no host registered one: every metric call does nothing."""

    def __getattr__(self, name: str) -> Callable[..., None]:
        return lambda *a, **k: None


_NULL = _NullMetrics()


def set_metrics(getter: Callable[[], Any]) -> None:
    global _metrics
    _metrics = getter


def metrics() -> Any:
    """The host's Prometheus-style sink (``inc_counter`` / ``observe_histogram`` / ``set_gauge`` / ``set_counter`` /
    ``clear_model_labels``), or a sink that ignores every call."""
    return _metrics() if _metrics is not None else _NULL


def set_engine_views(
    get_engine: Callable[[], Any], get_model_manager: Callable[[], Any]
) -> None:
    """Register a host module's getters. A host imported under two names (``yunshu_gateway`` and
    ``python.yunshu_gateway``) registers twice, each with its own singletons: the answer is the one that holds
    an initialised manager / engine, preferring a manager with registered entries."""
    _engines.append((get_engine, get_model_manager))


def _first(pick: int) -> Any:
    fallback = None
    for views in _engines:
        got = views[pick]()
        if got is None:
            continue
        if pick == 1 and getattr(got, "_entries", None):
            return got
        fallback = fallback if fallback is not None else got
    return fallback


def engine_views() -> tuple[Callable[[], Any], Callable[[], Any]]:
    """``(get_engine, get_model_manager)`` of the host; both return None when no host registered."""
    return (lambda: _first(0), lambda: _first(1))


def set_aggregator(getter: Callable[[], Any]) -> None:
    global _aggregator
    _aggregator = getter


def aggregator() -> Any | None:
    """The host's request aggregator (``get_summary(window_seconds=...)``), or None."""
    return _aggregator() if _aggregator is not None else None
