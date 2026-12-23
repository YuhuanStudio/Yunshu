"""In-flight request tracking for the non-LLM engines.

The ModelManager only auto-evicts (LRU / memory-pressure) a model it can PROVE is
idle — i.e. whose engine exposes a callable ``has_active_requests()`` returning
False (see model_manager._find_lru_victim + _unload_model_locked's fail-safe).
LLM/VLM engines have this (Engine._active_count). The media engines
(Image/Video/TTS/ASR/STS/OCR) did NOT, so they were eviction-EXEMPT: under memory
pressure their idle weights could never be reclaimed (→ MemoryError on the next LLM
load) and the selector had to skip them to avoid a livelock.

This module gives those engines a real, leak-proof in-flight counter so they can
participate in safe LRU eviction. The try/finally that guarantees the decrement
lives in ONE place (the decorators), so no per-method hand-written counter can leak
(a leaked counter would make a model permanently un-evictable — the soft version of
the bug we are fixing).

CRITICAL: decorate EVERY public generation entry point — including the streaming
(async-generator) ones. A method left untracked reports idle while it runs, so the
model could be torn down mid-generation (the crash the fail-safe prevents). Decorating a
method that internally calls another decorated method is fine: the count just rises
to 2 and falls back symmetrically; has_active_requests only tests > 0.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import threading
from typing import TYPE_CHECKING, Any

# Engines (by id) whose request this task already passed through the ledger: a decorated entry point that calls another one
# (``generate`` -> ``generate_image``) is admitted once, not twice against its own lease.
_ADMITTED: contextvars.ContextVar[tuple[int, ...]] = contextvars.ContextVar(
    "yunshu_ledger_admitted", default=()
)


class ActiveRequestMixin:
    """Mix in to give an engine a thread-safe in-flight request counter and the
    ``has_active_requests()`` the ModelManager probes. The state is created in
    ``__new__`` so it exists however the instance was built (``__init__`` need not
    cooperate, ``Cls.__new__(Cls)`` in a test is fine)."""

    if TYPE_CHECKING:
        _active_lock: threading.Lock
        _active_count: int

    def __new__(cls, *args, **kwargs):
        self = super().__new__(cls)
        self._active_lock = threading.Lock()
        self._active_count = 0
        return self

    def has_active_requests(self) -> bool:
        with self._active_lock:
            return self._active_count > 0

    @contextlib.contextmanager
    def holding(self):
        """Count as in use across several requests of one job (a reply spoken piece by piece), so an idle or
        memory eviction cannot take the model between them."""
        self._active_inc()
        try:
            yield
        finally:
            self._active_dec()

    def workspace_bytes(self, entry: str, params: dict[str, Any]) -> int:
        """Transient peak (bytes) the public entry point ``entry`` needs beyond the resident weights, from its named
        arguments; 0 = no estimate, not admitted. Subclasses with a measured working-set formula override it."""
        return 0

    def _admission(self, method, args: tuple, kwargs: dict):
        """The ledger's admission for one request of this engine: wait for headroom and hold a workspace lease for its
        estimate (0 = an entry point with no measured formula yet: no lease, but the request still counts as GPU-busy
        for the idle timer). A call already inside an admitted request (``generate`` -> ``generate_image``) is not
        admitted twice."""
        if id(self) in _ADMITTED.get():
            return contextlib.nullcontext()
        try:
            params = dict(
                inspect.signature(method).bind_partial(self, *args, **kwargs).arguments
            )
        except TypeError:
            return (
                contextlib.nullcontext()
            )  # the call itself is malformed: the method raises its own error
        params.pop("self", None)
        estimate = self.workspace_bytes(method.__name__, params)
        return _admitted(self, estimate)

    async def run_on_mlx(self, fn, *args, workspace: int = 0):
        """Run ``fn(*args)`` on the MLX thread as this engine's in-flight request (see ``run_leased``);
        ``workspace`` (bytes the call needs beyond the weights) is admitted through the memory ledger first."""
        from .mlx_executor import run_leased

        async with (
            contextlib.nullcontext()
            if id(self) in _ADMITTED.get()
            else _admitted(self, max(0, workspace))
        ):
            return await run_leased(
                lambda: self._active_inc(), lambda _t: self._active_dec(), fn, *args
            )

    def _active_inc(self) -> None:
        with self._active_lock:
            self._active_count += 1

    def _active_dec(self) -> None:
        with self._active_lock:
            self._active_count = max(0, self._active_count - 1)


@contextlib.asynccontextmanager
async def _admitted(engine, estimate: int):
    from .memory_ledger import get_ledger

    async with get_ledger().request(
        f"{type(engine).__name__}:{getattr(engine, 'model_name', '')}", estimate
    ):
        token = _ADMITTED.set((*_ADMITTED.get(), id(engine)))
        try:
            yield
        finally:
            # ValueError: a streaming entry point closed from another task's context
            with contextlib.suppress(ValueError):
                _ADMITTED.reset(token)


def tracks_active(method):
    """Wrap an ``async def`` (coroutine) entry point so the engine counts it as an
    in-flight request for its whole duration; the decrement is guaranteed via
    finally (success, exception, or cancellation)."""

    @functools.wraps(method)
    async def _wrapper(self, *args, **kwargs):
        self._active_inc()
        try:
            async with self._admission(method, args, kwargs):
                return await method(self, *args, **kwargs)
        finally:
            self._active_dec()

    _wrapper.admits = True  # the guard test: every public entry point of a ModalityEngine passes the ledger seam
    return _wrapper


def tracks_active_gen(method):
    """Wrap an ``async def`` async-generator entry point. The decrement runs when
    the wrapper generator is closed — normal exhaustion, an exception, or the
    consumer breaking early (which triggers aclose on GC). Preserves streaming."""

    @functools.wraps(method)
    async def _wrapper(self, *args, **kwargs):
        self._active_inc()
        try:
            async with self._admission(method, args, kwargs):
                async for item in method(self, *args, **kwargs):
                    yield item
        finally:
            self._active_dec()

    _wrapper.admits = True
    return _wrapper
