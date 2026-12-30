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
        # id(record) -> global install sequence (tests append bare records to _saved)
        self._seqs: dict[int, int] = {}
        # global order of the latest setattr (install_registry restores newest first)
        self.last_seq = 0

    next_seq = staticmethod(_next_seq)

    @staticmethod
    def _is_instance(obj: Any) -> bool:
        return (
            (hasattr(obj, "__dict__") and "_yunshu_binding_base" in vars(obj))
            or not (inspect.isclass(obj) or isinstance(obj, types.ModuleType))
        ) and hasattr(obj, "__dict__")

    def _prune(self) -> None:
        alive = []
        for r in self._saved:
            if isinstance(r[0], weakref.ref) and r[0]() is None:
                self._seqs.pop(id(r), None)
            else:
                alive.append(r)
        self._saved = alive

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
                stash = obj.__dict__.get(_STASH)
                if stash is None:
                    stash = {}
                    if inspect.isclass(obj):
                        setattr(obj, _STASH, stash)
                    else:
                        obj.__dict__[_STASH] = stash
                token = object()
                stash[token] = old
                old = token
        rec = (target, name, old)
        self._saved.append(rec)
        self.last_seq = _next_seq()
        self._seqs[id(rec)] = self.last_seq
        setattr(obj, name, value)  # noqa: B010

    def bind(self, module: Any, name: str, value: Any) -> None:
        """Bind a method (including special methods) to one instance, with weak undo bookkeeping."""
        from ..blocks.owned import instance_class

        self.setattr(instance_class(module), name, value)

    def newest_seq(self) -> int:
        """Install sequence of the newest record still held (0 when none)."""
        return self._seqs.get(id(self._saved[-1]), self.last_seq) if self._saved else 0

    def _pop(self) -> tuple[Any, str, Any]:
        rec = self._saved.pop()
        self._seqs.pop(id(rec), None)
        return rec

    def restore_newest(self) -> None:
        """Undo only the newest record (the registry interleaves records of several sets)."""
        if self._saved:
            self._undo(*self._pop())

    def restore(self) -> None:
        while self._saved:
            self._undo(*self._pop())

    @staticmethod
    def _undo(obj: Any, name: str, old: Any) -> None:
        if isinstance(obj, weakref.ref):
            obj = obj()
            if obj is None:
                return
            old = obj.__dict__.get(_STASH, {}).pop(old, _MISSING)
        if old is _MISSING:
            # an attribute only inherited (another set's patch on a base) is not this record's to delete
            if name in vars(obj):
                delattr(obj, name)
        else:
            setattr(obj, name, old)  # noqa: B010

    def __len__(self) -> int:
        return len(self._saved)

    def __enter__(self) -> PatchSet:
        return self

    def __exit__(self, *exc: object) -> None:
        self.restore()
