"""Scoped monkeypatching: every attribute a load-time patch replaces is recorded so ``restore`` puts it back (SCOPE T-87).

Unregistered patches cannot be undone, which makes a second model load, a test, or a probe inherit the first one's state.
A ``PatchSet`` is the one way an ``install`` rebinds upstream code: ``setattr`` records the original (or its absence), and
``restore`` undoes the records in reverse order. Single Metal thread: install and restore run on it, never concurrently.
"""

from __future__ import annotations

import inspect
import types
import weakref
from typing import Any

_MISSING = object()


class PatchSet:
    def __init__(self) -> None:
        # the target is held by a weakref when it is an instance (a loaded model): a model swap must free the weights
        self._saved: list[tuple[Any, str, Any]] = []

    @staticmethod
    def _hold(obj: Any) -> Any:
        if inspect.isclass(obj) or isinstance(obj, types.ModuleType):
            return obj
        try:
            return weakref.ref(obj)
        except TypeError:
            return obj

    def setattr(self, obj: Any, name: str, value: Any) -> None:
        self._saved.append(
            (
                self._hold(obj),
                name,
                obj.__dict__.get(name, _MISSING)
                if hasattr(obj, "__dict__")
                else getattr(obj, name, _MISSING),
            )
        )
        setattr(obj, name, value)  # noqa: B010

    def restore(self) -> None:
        while self._saved:
            obj, name, old = self._saved.pop()
            if isinstance(obj, weakref.ref):
                obj = obj()
                if obj is None:
                    continue
            if old is _MISSING:
                if hasattr(obj, name):
                    delattr(obj, name)
            else:
                setattr(obj, name, old)  # noqa: B010

    def __len__(self) -> int:
        return len(self._saved)

    def __enter__(self) -> PatchSet:
        return self

    def __exit__(self, *exc: object) -> None:
        self.restore()
