"""Engagement counters: proof that an optimization ran on the real serving path.

``count("one_token_greedy")`` at the place an optimization is chosen or applied (once per request, per step batch or per
load, never per token inside a kernel); ``/v1/yunshu/status`` reports ``optimizations: {name: {count, last_ms}}``. A served
verification cell reads the counter before and after a request, so a silent fallback or a removed optimization fails a cell
instead of passing unnoticed. Names are the keys of ``path_matrix.json`` ``features``. A dict increment under a lock: no
allocation after the first call of a name.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

_lock = threading.Lock()
_counts: dict[str, int] = {}
_last: dict[str, float] = {}


def count(name: str, n: int = 1) -> None:
    with _lock:
        _counts[name] = _counts.get(name, 0) + n
        _last[name] = time.time()


@contextmanager
def timed(name: str):
    """Count one use of ``name`` and keep how long the block took (the last duration in ms) in ``last_ms``."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        with _lock:
            _counts[name] = _counts.get(name, 0) + 1
            _last[name] = time.time()
            _ms[name] = round((time.perf_counter() - t0) * 1000.0, 3)


_ms: dict[str, float] = {}


def snapshot() -> dict[str, dict]:
    """``{name: {count, last_ms}}``; ``last_ms`` is the last ``timed`` duration, else null."""
    with _lock:
        return {
            k: {"count": v, "last_ms": _ms.get(k)} for k, v in sorted(_counts.items())
        }


def reset() -> None:
    with _lock:
        _counts.clear()
        _last.clear()
        _ms.clear()
