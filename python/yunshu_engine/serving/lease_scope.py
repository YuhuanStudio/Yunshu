"""Which request, connection or session holds which model (``ModelManager`` asks before it unloads one)."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..request_tracker import current_priority, current_request_info
from .work_scheduler import POLICY

if TYPE_CHECKING:
    from ..model_manager import ModelEntry

_lease_scope_var: contextvars.ContextVar[LeaseScope | None] = contextvars.ContextVar(
    "yunshu_lease_scope", default=None
)


def lease_scope_now() -> LeaseScope | None:
    """The scope of the running code; None on a thread without a request's context."""
    return _lease_scope_var.get()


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
        self.gone = gone  # whether the client has left
        self._info: Any = None
        self._priority = 0

    def background(self) -> bool:
        """The class of the request now (a recognized title request is lowered after it began)."""
        return POLICY.is_background(
            getattr(self._info, "scheduling_priority", self._priority)
        )

    def add(self, entry: ModelEntry) -> bool:
        if self.closed:
            return False
        self._info = current_request_info.get()
        self._priority = current_priority.get()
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


@contextlib.contextmanager
def lease_scope(gone: Callable[[], bool] = lambda: False):
    scope = LeaseScope(gone)
    token = _lease_scope_var.set(scope)
    try:
        yield scope
    finally:
        _lease_scope_var.reset(token)
        scope.release()
