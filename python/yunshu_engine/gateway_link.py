"""What the engine package needs from whatever front end hosts it, without importing one.

The gateway (or any other host) registers its Prometheus sink and the request
aggregator here at import; the engine reads them through these functions and gets a no-op / empty answer when no host
registered (a CLI-only or test process). ``tests/unit/test_import_direction.py`` pins that ``yunshu_engine`` imports no
front-end package.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_metrics: Callable[[], Any] | None = None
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


def set_aggregator(getter: Callable[[], Any]) -> None:
    global _aggregator
    _aggregator = getter


def aggregator() -> Any | None:
    """The host's request aggregator (``get_summary(window_seconds=...)``), or None."""
    return _aggregator() if _aggregator is not None else None
