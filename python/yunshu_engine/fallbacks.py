"""Process-wide count of kernel/path fallbacks, logged once per kind with the shape that caused it.

A fused kernel that cannot take a shape falls back to the upstream path (correct, slower). That must
never be silent: ``record`` counts every fallback and logs the first one of each kind at WARNING.
``counts()`` feeds the ``/monitoring/kernel-fallbacks`` route.
"""

from __future__ import annotations

import contextlib
import logging
import threading

logger = logging.getLogger(__name__)
_LOCK = threading.Lock()
_COUNTS: dict[str, int] = {}
_FIRST: dict[str, str] = {}


def _detail_text(detail) -> str:
    try:
        return str(detail()) if callable(detail) else str(detail)
    except (
        Exception
    ) as exc:  # a detail probe must never fail the inference call that hit the fallback
        return f"<detail unavailable: {type(exc).__name__}: {exc}>"


def record(kind: str, detail, *, expected: bool = False) -> bool:
    """Count one fallback of ``kind``; log it once per process. Returns True on the first one.

    ``detail`` may be a zero-argument callable: it is evaluated only for the first event of a kind,
    so hot-path call sites pay one lock and one dict update per fallback. ``expected``: this Mac has no such hardware,
    which is nothing to warn about.
    """
    with _LOCK:
        _COUNTS[kind] = _COUNTS.get(kind, 0) + 1
        first = kind not in _FIRST
        if first:
            _FIRST[kind] = ""
    if first:
        # outside the lock: the text's probe may itself record a fallback (the lock is not reentrant)
        text = _detail_text(detail)
        with _LOCK:
            _FIRST[kind] = text
        logger.log(
            logging.INFO if expected else logging.WARNING,
            "Kernel fallback (%s): %s; using the upstream path",
            kind,
            text,
        )
    return first


def counts() -> dict[str, dict[str, object]]:
    with _LOCK:
        return {k: {"count": n, "first": _FIRST.get(k, "")} for k, n in _COUNTS.items()}


def reset() -> None:
    with _LOCK:
        _COUNTS.clear()
        _FIRST.clear()


@contextlib.contextmanager
def untraced():
    """Counts and first-detail records made inside the block are put back on exit (the load probe's own fallbacks are not served traffic)."""
    with _LOCK:
        saved = (dict(_COUNTS), dict(_FIRST))
    try:
        yield
    finally:
        with _LOCK:
            _COUNTS.clear()
            _COUNTS.update(saved[0])
            _FIRST.clear()
            _FIRST.update(saved[1])
