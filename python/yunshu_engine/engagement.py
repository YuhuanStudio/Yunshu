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

# Family counters the round driver feeds without importing a family: a family module appends its callback when it
# is imported. step: (rows, batch) once per decode step; request_end: (mtp, tokens, batch) when rows finish. ``batch`` is
# the driver's decode set: a family counts its own rows only.
STEP_HOOKS: list = []
REQUEST_END_HOOKS: list = []


def step(rows: int, batch=None) -> None:
    for hook in STEP_HOOKS:
        hook(rows, batch)


def request_end(*, mtp: bool, tokens: int, batch=None) -> None:
    for hook in REQUEST_END_HOOKS:
        hook(mtp=mtp, tokens=tokens, batch=batch)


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


# Counters for a call site too hot for the lock in ``count`` (every projection of every decode step): the site
# increments ``cell[0]`` (one unlocked int add, the GIL makes it safe enough for a telemetry count) and the snapshot
# reads it relative to the last ``reset``.
_cheap: dict[str, list[int]] = {}
_cheap_base: dict[str, int] = {}


def cheap(name: str) -> list[int]:
    """The one-element counter cell of ``name`` (created once; the caller keeps it and does ``cell[0] += 1``)."""
    with _lock:
        return _cheap.setdefault(name, [0])


def bump(name: str, n: int = 1) -> None:
    """``cheap(name)[0] += n``: a counter for a site that does not keep its cell."""
    (_cheap.get(name) or cheap(name))[0] += n


def value(name: str) -> int:
    """What the cheap counter ``name`` counted since the last ``reset``."""
    cell = _cheap.get(name)
    return 0 if cell is None else cell[0] - _cheap_base.get(name, 0)


def snapshot() -> dict[str, dict]:
    """``{name: {count, last_ms}}``; ``last_ms`` is the last ``timed`` duration, else null."""
    with _lock:
        out = {
            k: {"count": v, "last_ms": _ms.get(k)} for k, v in sorted(_counts.items())
        }
        for k, cell in _cheap.items():
            n = cell[0] - _cheap_base.get(k, 0)
            if n > 0:
                out[k] = {"count": n, "last_ms": None}
        return dict(sorted(out.items()))


def reset() -> None:
    with _lock:
        _counts.clear()
        _last.clear()
        _ms.clear()
        _cheap_base.update({k: cell[0] for k, cell in _cheap.items()})


@contextmanager
def untraced():
    """Counters changed inside the block are put back on exit (a load probe's block uses must not show as served traffic)."""
    with _lock:
        saved = (
            dict(_counts),
            dict(_last),
            dict(_ms),
            {k: cell[0] for k, cell in _cheap.items()},
        )
    try:
        yield
    finally:
        with _lock:
            _counts.clear()
            _counts.update(saved[0])
            _last.clear()
            _last.update(saved[1])
            _ms.clear()
            _ms.update(saved[2])
            for k, cell in _cheap.items():
                cell[0] = saved[3].get(k, 0)
