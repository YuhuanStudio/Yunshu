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


_STASH = "__yunshu_patch_old__"
_SEQ = 0


def _next_seq() -> int:
    global _SEQ
    _SEQ += 1
    return _SEQ


class PatchSet:
    """Records are (target, name, old). For a loaded instance the target is a weakref and the old value is stashed in the
    instance's own ``__dict__``: an old bound method or closure of the model then forms a cycle the collector frees, instead
    of the PatchSet pinning the weights."""

    def __init__(self) -> None:
        self._saved: list[tuple[Any, str, Any]] = []
        self.last_seq = 0  # global order of the latest setattr (install_registry restores newest first)

    next_seq = staticmethod(_next_seq)

    @staticmethod
    def _is_instance(obj: Any) -> bool:
        return not (
            inspect.isclass(obj) or isinstance(obj, types.ModuleType)
        ) and hasattr(obj, "__dict__")

    def _prune(self) -> None:
        self._saved = [
            r
            for r in self._saved
            if not (isinstance(r[0], weakref.ref) and r[0]() is None)
        ]

    def setattr(self, obj: Any, name: str, value: Any) -> None:
        self._prune()
        old = (
            obj.__dict__.get(name, _MISSING)
            if hasattr(obj, "__dict__")
            else getattr(obj, name, _MISSING)
        )
        target: Any = obj
        if self._is_instance(obj):
            try:
                target = weakref.ref(obj)
            except TypeError:
                target = obj
            else:
                stash = obj.__dict__.setdefault(_STASH, {})
                token = object()
                stash[token] = old
                old = token
        self._saved.append((target, name, old))
        self.last_seq = _next_seq()
        setattr(obj, name, value)  # noqa: B010

    def restore(self) -> None:
        while self._saved:
            obj, name, old = self._saved.pop()
            if isinstance(obj, weakref.ref):
                obj = obj()
                if obj is None:
                    continue
                old = obj.__dict__.get(_STASH, {}).pop(old, _MISSING)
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
