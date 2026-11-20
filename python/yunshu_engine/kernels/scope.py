"""Family scope: which architecture's forward is running, and that family's kernel switches.

Shared upstream classes (the Qwen3.5 GDN / attention / verify seams) are patched once per process and read by both Qwen3.5
and Flash-Next. Switches such as split-invariant prefill or row-exact dense verify used to be one process-global value, so
whichever family loaded last decided for all. Now each family's switches are saved per family (written at load by that
family) and the module-level variables the hot readers use (``_STATE["active"]``, ``_enabled`` ...) hold the ACTIVE family's
values: ``family_scope(name)`` loads that family's saved values into them when the family changes (a compare when it does not),
so a forward reads exactly what it read before families existed (an inline module read, no lookup, no call).

Every switch is declared once with ``bind(key, get, set, unset)``: ``get`` / ``set`` read and write the module's live value,
``unset`` is what a family that never wrote the key sees (a constant, or ``BASE``: the module's value before any scope).
Single Metal thread: jobs run one at a time, so a switch applied at scope entry holds for the whole job.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

_FAMILY: ContextVar[str | None] = ContextVar("yunshu_family_scope", default=None)
_STATE: dict[str, dict[str, Any]] = {}  # family -> its saved switches
_BOUND: dict[str, tuple[Callable[[], Any], Callable[[Any], None], Any]] = {}
_BASE: dict[
    str, Any
] = {}  # live values captured when the first family was activated (what BASE means)
_ACTIVE: list[str | None] = [
    None
]  # the family whose values are live (a list: no `global` in hot-ish helpers)


class ScopeError(RuntimeError):
    pass


class _Base:
    def __repr__(self) -> str:
        return "BASE"


BASE = _Base()


def bind(
    key: str, get: Callable[[], Any], set: Callable[[Any], None], unset: Any = BASE
) -> None:
    """Declare a per-family switch (see the module docstring)."""
    _BOUND[key] = (get, set, unset)


def _apply(name: str, keys: Any = None) -> None:
    saved = _STATE.get(name, {})
    for key in _BOUND if keys is None else keys:
        if key not in _BOUND:
            continue
        get, set_, unset = _BOUND[key]
        if key in saved:
            set_(saved[key])
        else:
            set_(_BASE.get(key, get()) if unset is BASE else unset)


def activate(name: str | None) -> None:
    """Make ``name``'s saved switches the live ones (a no-op for the family that is already live or for no family)."""
    if name is None or _ACTIVE[0] == name:
        return
    if not _BASE:
        _BASE.update({key: bound[0]() for key, bound in _BOUND.items()})
    _apply(name)
    _ACTIVE[0] = name


@contextlib.contextmanager
def family_scope(name: str | None):
    token = _FAMILY.set(name)
    try:
        activate(name)
        yield
    finally:
        _FAMILY.reset(token)


def current() -> str | None:
    return _FAMILY.get()


def set_state(family: str, **values: Any) -> None:
    """Write ``family``'s switches (the loader of that family; never another family's). Live at once when it is the active one."""
    _STATE.setdefault(family, {}).update(values)
    if _ACTIVE[0] == family:
        _apply(family, values)


def reset() -> None:
    """Forget every family's switches and put the captured module values back (tests, a full unload)."""
    _STATE.clear()
    if _BASE:
        for key, value in _BASE.items():
            if key in _BOUND:
                _BOUND[key][1](value)
    _BASE.clear()
    _ACTIVE[0] = None


def lookup(key: str) -> Any:
    """The current family's SAVED value of ``key``, or None when no family state exists: load-time and test reads, not a
    forward's (a forward reads the live module value). With two or more families holding state a lookup outside
    ``family_scope`` raises: no last-loaded-wins guess."""
    name = _FAMILY.get()
    if name is None:
        if len(_STATE) > 1:
            raise ScopeError(
                f"read outside family_scope with several families loaded: {sorted(_STATE)}"
            )
        entry = next(iter(_STATE.values()), None)
    else:
        entry = _STATE.get(name)
    return None if entry is None else entry.get(key)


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
