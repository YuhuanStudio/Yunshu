"""Time a closure spends on the MLX thread, charged to the request that queued it.

A request's wall time includes waiting for the GPU thread behind other models, so a rate divided by it understates
what the model did. The gateway sets a sink (``busy_sink``) for the non-text requests it tracks; the MLX executor
wraps every closure queued from inside such a request with :func:`timed`, which adds the closure's own run time to
the sink. Outside a tracked request nothing is wrapped.
"""

from __future__ import annotations

import contextvars
import functools
import time
from collections.abc import Callable
from typing import Any

busy_sink: contextvars.ContextVar[Callable[[float], None] | None] = (
    contextvars.ContextVar("yunshu_engine_busy_sink", default=None)
)


def timed(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` wrapped to report its run time to the current sink; ``fn`` itself when there is none."""
    sink = busy_sink.get()
    if sink is None:
        return fn

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            sink(time.perf_counter() - t0)

    return run
