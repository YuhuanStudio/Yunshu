"""Family scope: which architecture's forward is running, and that family's kernel switches.

Shared upstream classes (the Qwen3.5 GDN / attention / verify seams) are patched once per process and read by both Qwen3.5
and Flash-Next. Switches such as split-invariant prefill or row-exact dense verify used to be one process-global value, so
whichever family loaded last decided for all. Now every switch lives in per-family state, written at load by that family and
read through the scope the round driver sets around its forwards (``family_scope``). With two or more families holding state
and no scope set, ``get`` raises instead of guessing (a forward path outside the scope is a bug).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

_FAMILY: ContextVar[str | None] = ContextVar("yunshu_family_scope", default=None)
_STATE: dict[str, dict[str, Any]] = {}


# One forward's resolved switches: ``frame()`` reads every registered switch once when a forward starts and the hot readers
# (per layer, per projection) take the value from that dict instead of resolving the family chain again. Every write of a
# switch calls ``refresh()`` (module dicts that hold switches are ``Watched``), so a value read through the frame is always
# what the slow reader would return at that moment. Outside a frame (or outside a family scope) readers resolve as before.
_FRAME: ContextVar[dict[str, Any] | None] = ContextVar(
    "yunshu_forward_frame", default=None
)
_RESOLVERS: dict[str, Callable[[], Any]] = {}


class ScopeError(RuntimeError):
    pass


def register(key: str, resolve: Callable[[], Any]) -> None:
    """Declare a frame switch; ``resolve`` is the module's slow reader (it must not read the frame itself)."""
    _RESOLVERS[key] = resolve


def _resolve_all() -> dict[str, Any]:
    return {key: resolve() for key, resolve in _RESOLVERS.items()}


def frame_value(key: str) -> Any:
    """The active frame's value of ``key``; ``MISS`` when no frame is active (the caller resolves slowly)."""
    fr = _FRAME.get()
    return MISS if fr is None else fr[key]


MISS = object()


def refresh() -> None:
    """Re-resolve the active frame after a switch was written (no-op without a frame)."""
    fr = _FRAME.get()
    if fr is None:
        return
    token = _FRAME.set(None)  # the slow readers must not read the stale frame
    try:
        new = _resolve_all()
    finally:
        _FRAME.reset(token)
    fr.update(new)


@contextlib.contextmanager
def frame():
    """Resolve the family switches once for the forward run inside; a no-op outside a family scope or inside a frame."""
    if _FRAME.get() is not None or _FAMILY.get() is None:
        yield
        return
    token = _FRAME.set(_resolve_all())
    try:
        yield
    finally:
        _FRAME.reset(token)


class Watched(dict):
    """A module's state dict whose switch keys refresh the active frame when written (other keys, such as counters, don't)."""

    def __init__(self, *args: Any, switches: tuple[str, ...] = (), **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._switches = frozenset(switches)

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        if key in self._switches:
            refresh()

    def update(self, *args: Any, **kwargs: Any) -> None:
        super().update(*args, **kwargs)
        refresh()


@contextlib.contextmanager
def family_scope(name: str | None):
    token = _FAMILY.set(name)
    ftoken = _FRAME.set(None)  # one family per frame
    try:
        yield
    finally:
        _FRAME.reset(ftoken)
        _FAMILY.reset(token)


def current() -> str | None:
    return _FAMILY.get()


def set_state(family: str, **values: Any) -> None:
    """Write ``family``'s switches (the loader of that family; never another family's)."""
    _STATE.setdefault(family, {}).update(values)
    refresh()


def reset() -> None:
    _STATE.clear()
    refresh()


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
    entry = _STATE.get(name)  # no throwaway dict per call (hot path)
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
