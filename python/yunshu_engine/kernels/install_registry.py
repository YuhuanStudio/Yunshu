"""Registry of every load-time patch of upstream code: what is installed, in which order, and how to undo it.

Each patching module registers ``(name, uninstall, patches, requires)`` once at import. A ``PatchSet`` stamps a global
sequence number on every ``setattr``, so the registry knows the real install order without the modules saying it:
``restore_all`` calls the ``uninstall`` of every module that currently holds a patch, newest first (a later patch may
wrap an earlier one, so undoing in any other order would leave the older wrapper in place). The module's own
``uninstall`` is the unit, not the bare ``PatchSet.restore``, because it also clears the module's installed flag; with
the flag left set the next ``install`` would think the class is still patched.

``requires`` declares which registered installs must have run before this one; ``install_order`` returns a
dependency-closed order for a set of names (used by the engine to log and check the order it installs in, and by tests).

Single Metal thread: install and restore run on it, never concurrently.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import cast

from .patching import PatchSet

logger = logging.getLogger(__name__)


@dataclass
class _Entry:
    name: str
    uninstall: Callable[[], None]
    patches: PatchSet | None
    requires: tuple[str, ...]
    active: Callable[[], bool] | None
    touched: int = 0  # install sequence for entries without a PatchSet


_ENTRIES: dict[str, _Entry] = {}


def register(
    name: str,
    uninstall: Callable[[], None],
    *,
    patches: PatchSet | None = None,
    requires: Iterable[str] = (),
    active: Callable[[], bool] | None = None,
) -> None:
    """Register one patching module. Idempotent by name (a reload replaces the entry).

    ``patches`` is the module's PatchSet (install order and "holds a patch" come from it). A module that patches
    without a PatchSet passes ``active`` (is anything installed?) and calls ``touched(name)`` from its install.
    """
    if patches is None and active is None:
        raise ValueError(f"{name}: give a PatchSet or an active() probe")
    _ENTRIES[name] = _Entry(name, uninstall, patches, tuple(requires), active)


def touched(name: str) -> None:
    """Stamp the install order of an entry that has no PatchSet."""
    _ENTRIES[name].touched = PatchSet.next_seq()


def _is_active(e: _Entry) -> bool:
    if e.patches is not None and len(e.patches):
        return True
    return bool(e.active()) if e.active is not None else False


def _seq(e: _Entry) -> int:
    return max(e.patches.last_seq if e.patches is not None else 0, e.touched)


def names() -> list[str]:
    return sorted(_ENTRIES)


def active() -> list[str]:
    """Names currently holding a patch, oldest install first."""
    return [
        e.name
        for e in sorted((e for e in _ENTRIES.values() if _is_active(e)), key=_seq)
    ]


def restore_all() -> list[str]:
    """Undo every installed patch, newest first, record by record: patches of different modules
    interleave (A installs, B wraps A, A installs again), so undoing a whole module at a time would
    put a base back under a wrapper that was installed later. Entries without a PatchSet are
    uninstalled at their own place in that order. A failing step is logged and the rest still run;
    the failures are raised together at the end. Returns the names restored."""
    pending = [e for e in _ENTRIES.values() if _is_active(e)]
    failures: list[str] = []
    done: list[str] = []

    def attempt(label: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            logger.warning("restoring %s failed", label, exc_info=True)
            failures.append(f"{label}: {exc!r}")

    while True:
        with_records = [e for e in pending if e.patches is not None and len(e.patches)]
        bare = [e for e in pending if e.patches is None]
        best_record = max(
            with_records,
            key=lambda e: cast(PatchSet, e.patches).newest_seq(),
            default=None,
        )
        best_bare = max(bare, key=lambda e: e.touched, default=None)
        if best_record is None and best_bare is None:
            break
        if best_bare is not None and (
            best_record is None
            or best_bare.touched > cast(PatchSet, best_record.patches).newest_seq()
        ):
            attempt(best_bare.name, best_bare.uninstall)
            done.append(best_bare.name)
            pending.remove(best_bare)
        else:
            record = cast(_Entry, best_record)
            attempt(record.name, cast(PatchSet, record.patches).restore_newest)
            if record.name not in done:
                done.append(record.name)
    # the module-level uninstalls clear their installed flags (the records are already undone)
    for e in reversed(sorted((e for e in pending if e.patches is not None), key=_seq)):
        attempt(e.name, e.uninstall)
    if done:
        logger.info("restored upstream patches: %s", ", ".join(done))
    if failures:
        raise RuntimeError("restore_all: " + "; ".join(failures))
    return done


def install_order(wanted: Iterable[str]) -> list[str]:
    """``wanted`` plus everything they require, dependencies first (stable for equal depth)."""
    out: list[str] = []
    seen: set[str] = set()

    def visit(n: str, stack: tuple[str, ...]) -> None:
        if n in seen:
            return
        if n in stack:
            raise ValueError("install dependency cycle: " + " -> ".join((*stack, n)))
        if n not in _ENTRIES:
            raise KeyError(f"unknown install {n!r}")
        for r in _ENTRIES[n].requires:
            visit(r, (*stack, n))
        seen.add(n)
        out.append(n)

    for n in wanted:
        visit(n, ())
    return out
