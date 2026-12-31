from __future__ import annotations

"""Active generation request tracking and cancellation.

Maintains a registry of in-progress generations that can be cancelled
via the /v1/cancel endpoint. Tracks request_id → cancellation Event mapping.
"""

import contextlib
import logging
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass

from .serving.work_scheduler import WorkClass, current_class

logger = logging.getLogger(__name__)

# set by the auth middleware per request; register() uses it as the default
# owner so /v1/cancel can enforce per-request ownership (the previous guard was dead —
# get_owner didn't exist). Best-effort: None where context doesn't propagate → the
# cancel guard stays permissive there (admin can always cancel), never a regression.
current_actor: ContextVar[str | None] = ContextVar("yunshu_current_actor", default=None)

# Set by the gateway's request-id middleware: the client-facing X-Request-Id of the
# HTTP request being served, and the per-request info box (``RequestInfo``). register()
# links the generation to both so /v1/requests/{id} and cancel-by-X-Request-Id work.
current_request_id: ContextVar[str | None] = ContextVar(
    "yunshu_current_request_id", default=None
)
current_request_info: ContextVar[object | None] = ContextVar(
    "yunshu_current_request_info", default=None
)
_kept: ContextVar[bool | None] = ContextVar("yunshu_request_kept", default=None)


def may_keep() -> bool:
    """False while the current request said ``X-Yunshu-Cache-Store: off``: every store that outlives a request and holds
    something of it (its text, tokens, media, state or reply) asks this before it writes. Reading a store is never refused.

    On another thread the request's context is missing: enter ``keeping`` there."""
    here = _kept.get()
    if here is not None:
        return here
    return bool(getattr(current_request_info.get(), "cache_store", True))


_probe: ContextVar[bool] = ContextVar("yunshu_probe_work", default=False)


def is_probe() -> bool:
    """True while the work in hand is **ours**, not a client's: a warm-up generation at boot, a rehearsal, a probe of the
    model. It runs the same code as a request and must not be counted as one (B-137): a probe in the finished-request
    totals, in ``/metrics`` or in the serve log puts a 15-token row into every latency median and hit rate.

    Two ways to be one, and either is enough: an HTTP request that asked not to be counted
    (``X-Yunshu-Internal: 1`` from a direct loopback peer, ``RequestInfo.internal``), or work that entered
    ``not_counted`` itself. On another thread the request's context is missing: enter ``not_counted`` there."""
    if _probe.get():
        return True
    return bool(getattr(current_request_info.get(), "internal", False))


@contextlib.contextmanager
def not_counted():
    """Mark this task's work as a probe of ours (see :func:`is_probe`)."""
    token = _probe.set(True)
    try:
        yield
    finally:
        _probe.reset(token)


@contextlib.contextmanager
def keeping(cancel_event):
    """Work for the request of ``cancel_event`` on a thread without its context (the MLX thread)."""
    token = _kept.set(bool(getattr(cancel_event, "cache_store", True)))
    try:
        yield
    finally:
        _kept.reset(token)


@dataclass
class ActiveGeneration:
    """Tracks a single in-progress generation."""

    request_id: str
    model: str
    created_at: float
    cancel_event: threading.Event
    owner: str | None = None  # actor/key that started it (for per-request cancel auth)
    client_request_id: str | None = None  # X-Request-Id of the HTTP request
    # Set when someone asked for the cancel (the cancel endpoints, a deadline); a disconnect or
    # the end of a stream also sets ``cancel_event`` but is not this. The gateway reports it as
    # ``x_yunshu.cancelled`` so a truncated answer is never mistaken for a finished one.
    cancelled: bool = False

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "cancelled" and value:
            # Lets the engine tell a requested cancel from a disconnect (orphan adoption).
            ev = self.__dict__.get("cancel_event")
            if ev is not None:
                ev.explicit_cancel = True

    @property
    def stats(self):
        """Live engine ``RunStats`` of this generation (None until the engine
        attaches one; the runner attaches it to the cancel event it is handed)."""
        return getattr(self.cancel_event, "run_stats", None)

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.created_at


class RequestTracker:
    """Registry for tracking and cancelling active generations."""

    def __init__(self):
        self._active: dict[str, ActiveGeneration] = {}
        # client X-Request-Id -> engine request id (completion id)
        self._aliases: dict[str, str] = {}
        self._lock = threading.Lock()

    def register(
        self, request_id: str, model: str = "", owner: str | None = None
    ) -> ActiveGeneration:
        """Register a new generation request. Returns ActiveGeneration with cancel_event."""
        gen = ActiveGeneration(
            request_id=request_id,
            model=model,
            created_at=time.monotonic(),
            cancel_event=threading.Event(),
            owner=owner if owner is not None else current_actor.get(),
            client_request_id=current_request_id.get(),
        )
        gen.cancel_event.client_request_id = gen.client_request_id or request_id  # type: ignore[attr-defined]
        gen.cancel_event.engine_request_id = request_id  # type: ignore[attr-defined]
        with self._lock:
            self._active[request_id] = gen
            if gen.client_request_id and gen.client_request_id != request_id:
                self._aliases[gen.client_request_id] = request_id
        info = current_request_info.get()
        # the live object, not its value: the user may change the class while the request runs
        work = getattr(info, "work", None) or current_class.get() or WorkClass()
        gen.cancel_event.work = work  # type: ignore[attr-defined]
        gen.cancel_event.subagent = getattr(info, "subagent", False)  # type: ignore[attr-defined]
        if info is not None:
            try:
                # X-Yunshu-Cache-Store: off. The engines read it from the cancel event they
                # are handed (same route as the priority): lookups run, nothing is stored.
                if not getattr(info, "cache_store", True):
                    gen.cancel_event.cache_store = False  # type: ignore[attr-defined]
                # the router's read of the request history (True / False / None): the reply's store
                echo = getattr(info, "client_echoes_reasoning", None)
                if echo is not None:
                    gen.cancel_event.client_echoes_reasoning = echo  # type: ignore[attr-defined]
                # a reply made in rounds (a search between them) or with several choices: each has its own record
                earlier = getattr(info, "earlier", None)
                before = getattr(info, "gen", None)
                if earlier is not None and before is not None:
                    earlier.append(before)
                info.gen = gen  # type: ignore[attr-defined]
                info.engine_request_id = request_id  # type: ignore[attr-defined]
                if getattr(info, "cancel_requested", False):
                    gen.cancelled = True
                    gen.cancel_event.set()  # cancelled before it reached the engine
            except Exception:
                logger.debug("request info link failed", exc_info=True)
        return gen

    def resolve(self, request_id: str) -> str:
        """Map a client X-Request-Id to the engine request id (identity when none)."""
        with self._lock:
            return self._aliases.get(request_id, request_id)

    def get(self, request_id: str) -> ActiveGeneration | None:
        """Look a generation up by its engine id or the client's X-Request-Id."""
        with self._lock:
            return self._active.get(self._aliases.get(request_id, request_id))

    def all_active(self) -> list[ActiveGeneration]:
        """Every user-facing in-flight generation (oldest first)."""
        with self._lock:
            gens = list(self._active.values())
        return sorted(
            (g for g in gens if not g.request_id.startswith("stream-")),
            key=lambda g: g.created_at,
        )

    def get_owner(self, request_id: str) -> str | None:
        """Return the actor/key that started a request (for per-request cancel auth).

        the /v1/cancel ownership guard probed `hasattr(tracker, "get_owner")`,
        which was always False (this method didn't exist) → any user could cancel any
        other user's request by id. Defining it (and threading `owner` through register)
        makes the guard live.
        """
        with self._lock:
            gen = self._active.get(self._aliases.get(request_id, request_id))
        return gen.owner if gen is not None else None

    def unregister(self, request_id: str) -> None:
        """Remove a completed generation from the registry."""
        with self._lock:
            gen = self._active.pop(request_id, None)
            cid = gen.client_request_id if gen is not None else None
            if cid and self._aliases.get(cid) == request_id:
                # Only drop the alias if it still points at us; fall back to another
                # live generation that shares the client id (duplicate id, n>1).
                other = next(
                    (
                        rid
                        for rid, g in self._active.items()
                        if g.client_request_id == cid and rid != cid
                    ),
                    None,
                )
                if other is None:
                    self._aliases.pop(cid, None)
                else:
                    self._aliases[cid] = other

    def cancel(self, request_id: str) -> bool:
        """Signal cancellation for a request (engine id or client X-Request-Id).
        Returns True if found."""
        with self._lock:
            gen = self._active.get(self._aliases.get(request_id, request_id))
        if gen is None:
            # The client may already have disconnected (Stop): a generation parked for
            # orphan adoption is no longer registered here but is still decoding.
            from .orphan_adoption import get_registry

            return get_registry().cancel_request(request_id)
        gen.cancelled = True
        gen.cancel_event.set()
        logger.info(f"Generation cancelled: {request_id}")
        return True

    def cancel_all(self) -> int:
        """Cancel all active generations. Returns count of cancelled requests."""
        with self._lock:
            gens = list(self._active.values())
        count = 0
        for gen in gens:
            gen.cancelled = True
            gen.cancel_event.set()
            count += 1
        from .orphan_adoption import get_registry

        get_registry().cancel_all()
        logger.info(f"Cancelled all generations: {count}")
        return count

    def is_cancelled(self, request_id: str) -> bool:
        """Check if a request has been signalled for cancellation."""
        with self._lock:
            gen = self._active.get(request_id)
        if gen is None:
            return False
        return gen.cancel_event.is_set()

    def list_active(self, include_internal: bool = False) -> list[dict]:
        """List active generations with metadata.

        By default, filters out internal engine-level registrations
        (request IDs prefixed "stream-") so the public
        /v1/active-generations endpoint shows only the user-facing
        request IDs (one per request). Set include_internal=True for
        debug / shutdown drain views that need every in-flight handle.
        """
        with self._lock:
            gens = list(self._active.values())
        return [
            {
                "request_id": gen.request_id,
                "client_request_id": gen.client_request_id,
                "model": gen.model,
                "elapsed_s": round(gen.elapsed_s, 2),
            }
            for gen in gens
            if include_internal or not gen.request_id.startswith("stream-")
        ]

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)


_tracker: RequestTracker | None = None
_tracker_lock = threading.Lock()


def get_request_tracker() -> RequestTracker:
    """Get the global RequestTracker singleton (thread-safe)."""
    global _tracker
    if _tracker is None:
        with _tracker_lock:
            if _tracker is None:
                _tracker = RequestTracker()
    return _tracker
