"""Which request, connection or session holds which model (``ModelManager`` asks before it unloads one)."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable
from typing import TYPE_CHECKING

from .work_scheduler import WorkClass, current_class

if TYPE_CHECKING:
    from ..model_manager import ModelEntry

_lease_scope_var: contextvars.ContextVar[LeaseScope | None] = contextvars.ContextVar(
    "yunshu_lease_scope", default=None
)


def lease_scope_now() -> LeaseScope | None:
    """The scope of the running code; None on a thread without a request's context."""
    return _lease_scope_var.get()


def clear_with_request(held: dict) -> None:
    """Empty ``held``, a value in the request's context, when the request ends: the context itself outlives it."""
    scope = lease_scope_now()
    if scope is not None and not scope.closed:
        scope.held.append(held)


class LeaseScope:
    """Leases taken during one request/connection, released when it ends.

    ``ModelManager.get_engine`` attaches a lease for every engine it hands out
    while a scope is active (the gateway opens one per HTTP request / WebSocket
    in ``ModelLeaseMiddleware``), so unload / TTL / LRU eviction can never take
    a model away from a request between engine acquisition and the end of its
    response, errors and client disconnects included.
    """

    def __init__(self, gone: Callable[[], bool] = lambda: False) -> None:
        self._entries: list[ModelEntry] = []
        self.closed = False
        self.held: list[dict] = []  # emptied at the end
        self.gone = gone  # whether the client has left
        self._work: WorkClass | None = None

    def background(self) -> bool:
        """The class of the request now (it may change while the request runs)."""
        return self._work is not None and self._work.background

    def add(self, entry: ModelEntry) -> bool:
        if self.closed:
            return False
        self._work = current_class.get()
        entry.leases += 1
        entry.holders.append(self)
        self._entries.append(entry)
        return True

    def entries(self) -> list[ModelEntry]:
        return list(self._entries)

    def drop(self, entry: ModelEntry) -> None:
        """Give one model back before the end (a session changed to another one)."""
        while entry in self._entries:
            self._entries.remove(entry)
            entry.leases = max(0, entry.leases - 1)
            entry.holders.remove(self)

    def release(self) -> None:
        self.closed = True
        entries, self._entries = self._entries, []
        for entry in entries:
            entry.leases = max(0, entry.leases - 1)
            entry.holders.remove(self)
        # The request's context outlives it (a job kept for the reply cache, a cancelled asyncio timer), and with it this
        # object; ``gone`` holds the whole request, a body with pictures included. The answer no longer changes.
        left = bool(self.gone())
        self.gone = lambda: left
        held, self.held = self.held, []
        for value in held:
            value.clear()


@contextlib.contextmanager
def lease_scope(gone: Callable[[], bool] = lambda: False):
    scope = LeaseScope(gone)
    token = _lease_scope_var.set(scope)
    try:
        yield scope
    finally:
        _lease_scope_var.reset(token)
        scope.release()
