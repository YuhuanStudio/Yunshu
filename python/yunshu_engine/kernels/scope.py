"""Family scope: which architecture's forward is running, and that family's kernel switches.

Shared upstream classes (the Qwen3.5 GDN / attention / verify seams) are patched once per process and read by both Qwen3.5
and Flash-Next. Switches such as split-invariant prefill or row-exact dense verify used to be one process-global value, so
whichever family loaded last decided for all. Now every switch lives in per-family state, written at load by that family and
read through the scope the round driver sets around its forwards (``family_scope``). With two or more families holding state
and no scope set, ``get`` raises instead of guessing (a forward path outside the scope is a bug).
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import Any

_FAMILY: ContextVar[str | None] = ContextVar("yunshu_family_scope", default=None)
_STATE: dict[str, dict[str, Any]] = {}


class ScopeError(RuntimeError):
    pass


@contextlib.contextmanager
def family_scope(name: str | None):
    token = _FAMILY.set(name)
    try:
        yield
    finally:
        _FAMILY.reset(token)


def current() -> str | None:
    return _FAMILY.get()


def set_state(family: str, **values: Any) -> None:
    """Write ``family``'s switches (the loader of that family; never another family's)."""
    _STATE.setdefault(family, {}).update(values)


def reset() -> None:
    _STATE.clear()


def lookup(key: str) -> Any:
    """The current family's value of ``key``, or None when no family state exists (callers keep their unscoped fallback).

    With two or more families holding state a lookup outside ``family_scope`` raises: no last-loaded-wins guess."""
    name = _FAMILY.get()
    if name is None:
        if len(_STATE) > 1:
            raise ScopeError(
                f"a forward ran outside family_scope with several families loaded: {sorted(_STATE)}"
            )
        entry = next(iter(_STATE.values()), None)
    else:
        entry = _STATE.get(name)
    return None if entry is None else entry.get(key)


def flag(key: str, default: Any, unscoped: Any) -> Any:
    """A per-family switch: inside a scope the family's own value (``default`` when it never set one), outside a scope
    ``unscoped`` (the module's single-model value, unchanged behavior for one family and for direct callers)."""
    name = _FAMILY.get()
    if name is None:
        return unscoped
    entry = _STATE.get(name)  # no throwaway empty dict per call: this runs per projection per decode step
    return default if entry is None else entry.get(key, default)


def set_flag(key: str, value: Any) -> bool:
    """Write ``key`` for the current family; False when no scope is set (the caller then writes its module value)."""
    name = _FAMILY.get()
    if name is None:
        return False
    set_state(name, **{key: value})
    return True


def put(key: str, value: Any) -> bool:
    """Write ``key`` for the current family. True when the caller must also write its module-level value: no scope is
    set, or this is the only family holding state (a single-model process and direct callers keep the old behavior);
    with several families the module value stays out of it, so one family's load never rewrites another's switch."""
    name = _FAMILY.get()
    if name is None:
        return True
    set_state(name, **{key: value})
    return len(_STATE) <= 1


class ScopedExecutor:
    """An executor whose every job runs inside the owning engine's ``family_scope`` (the family is resolved when the job
    is submitted, so an engine built before its checkpoint is read still scopes correctly)."""

    def __init__(self, inner: Any, family: Any):
        self._inner = inner
        self._family = family

    def submit(self, fn, /, *args, **kwargs):
        name = self._family() if callable(self._family) else self._family

        def run():
            with family_scope(name):
                return fn(*args, **kwargs)

        return self._inner.submit(run)

    def __getattr__(self, attr):
        return getattr(self._inner, attr)
