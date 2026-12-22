"""Record which cache lock is taken while which is held (``tests/unit/test_apc_lock_order.py``)."""

from __future__ import annotations

import threading
from typing import Any


class Tracker:
    """Wraps locks by name; ``edges`` holds every (held, taken) pair seen on any thread."""

    def __init__(self) -> None:
        self.edges: set[tuple[str, str]] = set()
        self._held = threading.local()

    def _stack(self) -> list[str]:
        if not hasattr(self._held, "names"):
            self._held.names = []
        return self._held.names

    def took(self, name: str) -> None:
        stack = self._stack()
        if name not in stack:  # re-entering a lock already held is no new order
            self.edges.update((held, name) for held in stack)
        stack.append(name)

    def gave(self, name: str) -> None:
        stack = self._stack()
        for i in range(len(stack) - 1, -1, -1):
            if stack[i] == name:
                del stack[i]
                return

    def wrap(self, name: str, lock: Any) -> Tracked:
        return Tracked(self, name, lock)


class Tracked:
    def __init__(self, tracker: Tracker, name: str, inner: Any) -> None:
        self.tracker, self.name, self.inner = tracker, name, inner

    def acquire(self, *a: Any, **k: Any) -> bool:
        ok = self.inner.acquire(*a, **k)
        if ok:
            self.tracker.took(self.name)
        return ok

    def release(self) -> None:
        self.tracker.gave(self.name)
        self.inner.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()

    def __getattr__(self, item: str) -> Any:  # locked(), _is_owned() for a Condition
        return getattr(self.inner, item)
