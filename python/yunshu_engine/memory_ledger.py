"""The one memory ledger of the process: accounting, admission, pressure, eviction policy, idle return.

Before this module memory was handled by four mechanisms that did not know about each other: the
ModelManager's weights tracker (``_current_memory_bytes`` + a KV reserve ratio), the LLM runner's
``MemoryGate`` (per-request admission, LLM only), the ``ProcessMemoryEnforcer`` poll loop and the gateway's
``memory_pressure`` reject, plus a post-load pressure check and a runner-owned ``IdleMemory`` timer. Here they
are one object, ``get_ledger()``, that every model kind (LLM, VLM, OCR, omni, image, TTS, ASR, embedding,
rerank, classifier) uses the same way:

* **Accounts** - ``reserve(owner, kind, nbytes)`` returns a :class:`Lease`; kinds are ``weights`` (a loaded
  model), ``adapter`` (LoRA bytes on top of it) and ``workspace`` (one admitted request's transient peak).
  ``snapshot()`` lists every lease and every registered cache source, so each retained GiB has an owner.
* **Limits** - one place reads the Metal working set, the user ceiling (``YUNSHU_MAX_MEMORY_GB``), the
  residency budget the model manager loads against, and the active-memory pressure ratio.
* **Admission** - :meth:`admit` is the single request admission for every host. The LLM runner keeps its
  KV/prefill *estimator* (``MemoryGate``), whose host/budget arithmetic is :class:`HostAdmission` (shared with
  the ledger); a non-LLM engine asks for its workspace estimate and waits (never switches algorithm) or is
  refused with ``MemoryAdmissionError``.
* **Fit planning** - :func:`plan_fit` is the one "does this model fit, and whom would eviction free" calculation
  (load, ``fit_check`` and the console impact preview used to spell it three times).
* **Eviction policy** - :meth:`enforce` is the one trigger (over the residency budget, or over the
  working-set pressure threshold); the model manager supplies the mechanism (``Evictor``).
* **Idle** - :meth:`activity` scopes and registered busy sources give one busy flag for all hosts; the one
  ``IdleMemory`` timer (collect, trim) therefore also runs on a server that only serves images or speech.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, cast

from . import settings
from .apc.shared_budget import SharedBudget
from .idle_memory import IdleMemory, gpu_work
from .memory_admission import (
    COMPRESS_FREELY_BYTES,
    ESTIMATE_MARGIN,
    GIB,
    IDLE_WAIT_S,
    Decision,
    HostAdmission,
    MemoryAdmissionError,
    MemoryBusyError,
    ceiling_free_bytes,
    default_reserve_bytes,
    gate_limit,
    mlx_reclaimable_bytes,
    process_footprint,
    read_host,
    working_set_bytes,
)
from .serving.work_scheduler import PRESENCE, background_now

logger = logging.getLogger(__name__)


class Kind(StrEnum):
    """What a lease is for."""

    WEIGHTS = "weights"  # a loaded model
    WORKSPACE = "workspace"  # one admitted request's transient peak


class Evictor(Protocol):
    """The mechanism the ledger's eviction policy drives (``ModelManager``)."""

    def loaded_evictable(self) -> int: ...

    async def evict_lru(self, exclude: str | None = None) -> str | None:
        """Unload the least-recently-used idle model; its id, or None when nothing could be unloaded."""
        ...


@dataclass
class Lease:
    """A claim on memory. Releasing twice is harmless."""

    owner: str
    kind: str
    nbytes: int
    measured: int | None = None
    _ledger: MemoryLedger | None = field(default=None, repr=False)

    def resize(self, nbytes: int) -> None:
        if self._ledger is not None:
            self._ledger._resize(self, nbytes)

    def release(self) -> None:
        ledger, self._ledger = self._ledger, None
        if ledger is not None:
            ledger._drop(self)


class LoadLease(Lease):
    """The weights a load still has to bring into memory.

    The whole estimate is promised while the files are read. When the job that reads them is done, on its own thread, what
    it brought in leaves the promise in one step, before the load sends its own test request; the rest (weights that stay
    lazy, an estimate that was too high) stays promised until the load ends. Nothing is missed at any moment. The price:
    while the files are read, a part is both promised and in memory, so others see too little free memory and wait some
    seconds longer. A finer reading has no sure source: MLX counts a buffer before the file is read into it, and the
    process grows by other things as well."""

    def __init__(
        self,
        owner: str,
        nbytes: int,
        ledger: MemoryLedger,
        says: Callable[[str | None], None],
    ) -> None:
        super().__init__(owner, Kind.WORKSPACE, nbytes, None, ledger)
        self._host = ledger
        self._jobs = 0  # handed to a thread and not over
        self._ended = False
        # Set by the model manager: unload idle models for so many bytes, for the load's own test request. It holds the lock
        # an unload needs, so nobody else could. False: there is none.
        self.more_room: Callable[[int], Awaitable[bool]] | None = None
        # set by the model manager when the load is cancelled or the server stops: the reading ends at the next file
        self.given_up = threading.Event()
        self.short = 0  # what its test request lacked when it was refused
        self.first = 0  # what its test request needs in all
        # what the load waits for (None: nothing), for the status and the log
        self.says = says

    def brought(self, nbytes: int) -> None:
        """``nbytes`` of weights are in memory now: they leave the promise in one step (the reading thread says so per
        file, for what it read itself; nothing else is told apart from other work there). Raises when the load was
        given up meanwhile."""
        if self.given_up.is_set():
            raise RuntimeError("Model load cancelled")
        with self._host._lock:
            HostAdmission.forget_all()
            self.nbytes = max(0, self.nbytes - nbytes)

    def job_begins(self) -> None:
        with self._host._lock:
            self._jobs += 1

    def job_ends(self) -> None:
        with self._host._lock:
            self._jobs -= 1
            if self._ended and not self._jobs:
                self._drop()

    def release(self) -> None:
        """The load is over. If a thread still reads for it (the caller was cancelled, the thread is not), when that ends."""
        with self._host._lock:
            self._ended = True
            if not self._jobs:
                self._drop()

    def _drop(self) -> None:
        if self._ledger is not None:
            HostAdmission.forget_all()  # a reading from before the last weights came in does not show them
        super().release()

    def read(self, fn: Callable[[], Any]) -> Any:
        """Run ``fn``, which reads the weights and evaluates them, on the MLX thread, where nothing else runs meanwhile.
        Weights it leaves lazy have no buffer yet and stay promised."""
        before = self._host.active_bytes()
        result = fn()
        with self._host._lock:
            brought = max(0, self._host.active_bytes() - before)
            HostAdmission.forget_all()
            self.nbytes = max(0, self.nbytes - brought)
        return result


# the load the running code is a part of: what it asks for itself is not judged against its own promise
current_load: contextvars.ContextVar[LoadLease | None] = contextvars.ContextVar(
    "yunshu_current_load", default=None
)


# the thread that reads weight files beside the MLX thread: one, so it keeps one MLX CPU stream for good
_READER = ThreadPoolExecutor(1, thread_name_prefix="yunshu-weights")
_reads = [
    0,
    0,
]  # reads ever started, reads running: a probe beside a read measures that model's weights too
_reads_lock = threading.Lock()


def reads() -> tuple[int, int]:
    """``(started, running)`` reads on the reading thread; a probe is clean when none ran and none started."""
    with _reads_lock:
        return _reads[0], _reads[1]


def _counted(fn: Callable[..., Any]) -> Callable[..., Any]:
    def run(*args: Any) -> Any:
        with _reads_lock:
            _reads[0] += 1
            _reads[1] += 1
        try:
            return fn(*args)
        finally:
            with _reads_lock:
                _reads[1] -= 1

    return run


async def run_read(fn: Callable[[Callable[[int], None] | None], Any]) -> Any:
    """``fn(handed)``, the part of a load that reads files and touches no GPU stream, on the reading thread: the MLX
    thread goes on serving. ``handed(n)`` takes ``n`` bytes out of the load's promise (None outside a load). Like
    ``run_load``, the load keeps its promise until the job is over, even if the caller is cancelled."""
    load = current_load.get()
    if load is None:
        return await asyncio.wrap_future(_READER.submit(_counted(fn), None))
    load.job_begins()
    try:
        job = _READER.submit(_counted(fn), load.brought)
    except BaseException:
        load.job_ends()
        raise
    job.add_done_callback(lambda _: load.job_ends())
    return await asyncio.wrap_future(job)


async def run_load(executor: Any, fn: Callable[[], Any], *, on_mlx: bool = True) -> Any:
    """``fn``, the job that brings a model's weights in, on ``executor``. The load it belongs to keeps its promise until the
    job is over, even if the caller is cancelled. ``on_mlx``: that is the MLX thread, so what the job brings in can be told
    from other work; else it stays promised until the load ends."""
    load = current_load.get()
    if load is None:
        return await asyncio.get_running_loop().run_in_executor(executor, fn)
    load.job_begins()
    try:
        job = executor.submit(load.read, fn) if on_mlx else executor.submit(fn)
    except BaseException:
        load.job_ends()
        raise
    # also when it is cancelled before it began
    job.add_done_callback(lambda _: load.job_ends())
    return await asyncio.wrap_future(job)


# (the weights lease of the model a request runs on, the lease scope of the request or its session)
Asking = tuple[str | None, Any]


@dataclass(frozen=True)
class _Source:
    kind: str
    nbytes: Callable[[], int]
    evictable: bool
    reclaim: Callable[[int], int] | None
    order: int
    # bytes this cache has given back that are not free yet (the SSD writer still holds them)
    coming: Callable[[], int] | None = None


# How long a request that is short under the models' limit waits for memory that was just freed. macOS takes GPU buffers off
# the process later than MLX does: 1.5 GiB were still counted at the end of an unload and gone 0.5 s later (12-24).
SETTLE_S = 1.0

# How long a model counts as expected back after a reply that called tools. 4,889 such replies served 12-17 to 12-23:
# the next turn came within 541 s in 90 % of them, and 1,800 s would cover 1 % more.
AGENT_TURN_S = 600.0


# How long idle weights stay unwired after somebody needed their place, and after the Mac was short of room by itself.
WEIGHTS_OFF_S = 30.0
WEIGHTS_REST_S = 300.0
# How long released weights are in no reading of free memory: wired for a second, then on the active list. On the M5 1.4 of
# 16 GiB were back after 2.5 s, 4.9 after 3.5 (gpuq 1225-115343). Less than ``IDLE_WAIT_S``, or the request is refused before.
UNWIRE_S = 4.0

# How long an eviction after a load waits for bytes the SSD writer still holds.
RECLAIM_WAIT_S = 5.0


@dataclass(frozen=True)
class FitPlan:
    verdict: str  # "fits" | "tight" | "wont_fit"
    would_evict: tuple[str, ...]
    free_bytes: int
    free_after_bytes: int
    reason: str


def plan_fit(
    needed: int,
    budget: int,
    used: int,
    victims: list[tuple[str, int]],
    *,
    tight_share: float = 0.05,
) -> FitPlan:
    """Does ``needed`` fit in ``budget`` with ``used`` taken, and whom (LRU order, ``victims``) would eviction free.

    ``fits`` (room left over), ``tight`` (fits with under ``tight_share`` of the budget spare, or only after
    evicting), ``wont_fit``. Pure: the load path, ``fit_check`` and the console preview all call this one function
    with the same victim order, so they cannot disagree.
    """
    free = budget - used
    if needed <= free:
        spare = free - needed
        return FitPlan(
            "tight" if spare < budget * tight_share else "fits",
            (),
            free,
            free,
            "fits without evicting",
        )
    evict: list[str] = []
    after = free
    for model_id, nbytes in victims:
        evict.append(model_id)
        after += int(nbytes)
        if needed <= after:
            return FitPlan(
                "tight",
                tuple(evict),
                free,
                after,
                "fits only after evicting " + ", ".join(evict),
            )
    return FitPlan(
        "wont_fit",
        (),
        free,
        after,
        f"needs {needed / 1e9:.1f} GB, at most {after / 1e9:.1f} GB can be freed of a {budget / 1e9:.1f} GB budget",
    )


class MemoryLedger:
    # How often a held non-LLM request re-checks the headroom while it waits.
    HOLD_POLL_S = 0.05
    # a non-LLM request held this long behind running work is refused (503 + Retry-After) instead of hanging
    HOLD_MAX_S = 120.0
    RETRY_AFTER_S = 5
    # One enforcement pass never evicts more models than this.
    MAX_EVICTIONS_PER_PASS = 10

    def __init__(
        self,
        *,
        read: Callable[[], Any] = read_host,
        clock: Callable[[], float] = time.monotonic,
        active_bytes: Callable[[], int] | None = None,
        working_set: Callable[[], int | None] = working_set_bytes,
        submit: Callable[[Callable[[], None]], object] | None = None,
        footprint: Callable[[], int] = process_footprint,
    ) -> None:
        self._footprint = footprint
        self._weights_off_until = float("-inf")
        self._weights_kept = False
        self._unwired_at = float("-inf")
        self._beside_job = False
        self._model_left_at = float("-inf")
        self._lock = threading.RLock()
        self._leases: list[Lease] = []
        self._sources: dict[str, _Source] = {}
        self._busy_sources: dict[int, Callable[[], bool]] = {}
        self._running_sources: dict = {}
        self._grants: list[tuple[float, int]] = []  # (when, bytes), falling in bytes
        self._admitting = (
            0  # non-LLM requests between their admit verdict and their workspace lease
        )
        # the RAM budget the prefix caches of all loaded models share
        self.caches = SharedBudget(clock, lambda: self.total(Kind.WEIGHTS))
        # owner -> (when, prompt tokens) of each reply whose tool calls an agent is running now
        self._agent_turns: dict[str, list[tuple[float, int]]] = {}
        self._yieldable: dict = {}  # owner -> bytes background rows hold and would give up
        self._committed: dict[str, Callable[[], int]] = {}
        self._scopes = 0
        self._read = read
        self._clock = clock
        self._active = active_bytes or _mlx_active
        self._working_set = working_set
        self._submit = submit
        self._admission: HostAdmission | None = None
        self._idle: IdleMemory | None = None
        # Set by the model manager: unload idle models that give back what ``missing()`` says, asked again just before.
        # ``least``: None for a request that runs already. Else it cannot be served without: what has to come at least,
        # when all idle models are not enough for ``missing()``. It returns at once.
        self.unload_idle_models: Callable[[Callable[[], int], int | None], None] = (
            lambda missing, least: None
        )
        # Set by the model manager: (bytes of the models that could be unloaded now, bytes of those that could once their
        # requests end, their names), without pinned ones and those the asking request or its session uses. ``asking``: see
        # ``judge``. Any thread.
        self.other_models: Callable[[Asking | None], tuple[int, int, str]] = (
            lambda asking: (0, 0, "")
        )
        # The residency budget the model manager loads against (None = unlimited); set by whoever hosts models.
        self.budget_bytes: int | None = None
        self.holds = 0
        self.refusals = 0
        self.busy_refusals = 0
        # the last memory_busy refusal's wording and wall time (None until one happens), for /v1/yunshu/memory
        self.last_busy_reason: str | None = None
        self.last_busy_t: float | None = None
        # every judge() verdict by kind (admit / hold / refuse): the evidence that each host passes the one decision point
        self.verdicts = {"admit": 0, "hold": 0, "refuse": 0}
        self.enforcements = 0

    # ------------------------------------------------------------ accounts
    def reserve(
        self, owner: str, kind: str, nbytes: int, *, measured: int | None = None
    ) -> Lease:
        kind = Kind(kind)  # ValueError on an unknown kind
        lease = Lease(owner, kind, max(0, int(nbytes)), measured, self)
        with self._lock:
            self._leases.append(lease)
        return lease

    @contextlib.contextmanager
    def loading(
        self, owner: str, nbytes: int, says: Callable[[str | None], None]
    ) -> Iterator[LoadLease]:
        """A model of about ``nbytes`` is being loaded by the code inside. The promise ends once, whatever ends the load."""
        lease = LoadLease(owner, nbytes, self, says)
        with self._lock:
            self._leases.append(lease)
        token = current_load.set(lease)
        try:
            yield lease
        finally:
            try:
                lease.release()
            finally:
                # ValueError: an abandoned load is closed from another context
                with contextlib.suppress(ValueError):
                    current_load.reset(token)

    def _resize(self, lease: Lease, nbytes: int) -> None:
        with self._lock:
            lease.nbytes = max(0, int(nbytes))

    def _drop(self, lease: Lease) -> None:
        with self._lock:
            with contextlib.suppress(ValueError):
                self._leases.remove(lease)

    def has_weights(self) -> bool:
        with self._lock:
            return any(lease.kind == Kind.WEIGHTS for lease in self._leases)

    def total(self, kind: str | None = None, owner: str | None = None) -> int:
        with self._lock:
            return sum(
                lz.nbytes
                for lz in self._leases
                if (kind is None or lz.kind == kind)
                and (owner is None or lz.owner == owner)
            )

    def lease_of(self, owner: str, kind: str = Kind.WEIGHTS) -> Lease | None:
        with self._lock:
            return next(
                (lz for lz in self._leases if lz.owner == owner and lz.kind == kind),
                None,
            )

    def register_source(
        self,
        owner: str,
        kind: str,
        nbytes: Callable[[], int],
        *,
        evictable: bool,
        reclaim: Callable[[int], int] | None = None,
        order: int = 0,
        coming: Callable[[], int] | None = None,
    ) -> None:
        """A cache the ledger cannot lease for (its size changes on its own: APC RAM, a held reply cache): listed in
        :meth:`snapshot` with its live size so every retained GiB has an owner. ``evictable`` bytes count as room for
        admission; ``reclaim(want) -> freed`` (on the MLX thread) gives them back on demand, cheapest ``order`` first."""
        with self._lock:
            self._sources[owner] = _Source(
                kind, nbytes, evictable, reclaim, order, coming
            )

    def unregister_source(self, owner: str) -> None:
        with self._lock:
            self._sources.pop(owner, None)
        self.caches.leave(owner)

    def evictable_bytes(self) -> int:
        with self._lock:
            sources = [src for src in self._sources.values() if src.evictable]
        total = 0
        for src in sources:
            try:
                total += max(0, int(src.nbytes()))
            except Exception:  # noqa: BLE001
                logger.debug("ledger source size failed", exc_info=True)
        return total

    def snapshot(self) -> list[dict]:
        with self._lock:
            rows = [
                {
                    "owner": lz.owner,
                    "kind": lz.kind,
                    "bytes": lz.nbytes,
                    "measured_bytes": lz.measured,
                    "evictable": False,
                }
                for lz in self._leases
            ]
            sources = list(self._sources.items())
        for owner, src in sources:
            kind, evictable = src.kind, src.evictable
            try:
                size = int(src.nbytes())
            except Exception:  # noqa: BLE001 - a dying owner must not break the snapshot
                logger.debug("ledger source %s failed", owner, exc_info=True)
                continue
            rows.append(
                {
                    "owner": owner,
                    "kind": kind,
                    "bytes": size,
                    "measured_bytes": size,
                    "evictable": evictable,
                }
            )
        return rows

    # ------------------------------------------------------------- limits
    def working_set_bytes(self) -> int | None:
        """Metal's recommended working set (None when unknown)."""
        return self._working_set()

    def ceiling_gb(self) -> float | None:
        return cast("float | None", settings.get("YUNSHU_MAX_MEMORY_GB"))

    def hard_limit_bytes(self) -> int | None:
        """What requests are kept under: the user's ceiling and the working set, whichever is lower."""
        return gate_limit(self.ceiling_gb(), self.working_set_bytes())

    def active_bytes(self) -> int:
        return int(self._active())

    def pressure(self) -> float | None:
        """MLX active memory over the working set (None when the working set is unknown)."""
        limit = self.working_set_bytes()
        if not limit:
            return None
        return self.active_bytes() / float(limit)

    def ceiling_free(self) -> int | None:
        return ceiling_free_bytes(self.ceiling_gb())

    def reclaimable_bytes(self) -> int:
        return mlx_reclaimable_bytes()

    # ---------------------------------------------------------- admission
    def admission(self) -> HostAdmission:
        """The process-wide host headroom view non-LLM requests are judged against (the LLM runner's
        ``MemoryGate`` is a ``HostAdmission`` too, with the same ceiling and reclaim callables)."""
        with self._lock:
            if self._admission is None:
                reserve = settings.get("YUNSHU_MEMORY_RESERVE_GB")
                total = _physical_bytes()
                self._admission = HostAdmission(
                    reserve_bytes=(
                        int(float(reserve) * GIB)
                        if reserve is not None
                        else default_reserve_bytes(total)
                    ),
                    reclaimable=self._reclaimable_total,
                    ceiling_free=self.ceiling_free,
                    read=self._read,
                    clock=self._clock,
                )
                self._admission.apc_resident = self.evictable_bytes
            return self._admission

    def _reclaimable_total(self) -> int:
        return self.reclaimable_bytes()

    def register_committed_source(self, owner: str, nbytes: Callable[[], int]) -> None:
        """A host that does its own estimate-based admission (the LLM runner) reports, live, the part of its
        admitted requests that has not been materialized yet, so every other host's admission counts it as taken."""
        with self._lock:
            self._committed[owner] = nbytes

    def unregister_committed_source(
        self, owner: str, nbytes: Callable[[], int] | None = None
    ) -> None:
        """Drop ``owner``'s source; with ``nbytes`` only while it is still that callable (a reloaded engine's new
        runner registers under the same owner, and the old runner's close must not remove it)."""
        with self._lock:
            if nbytes is None or self._committed.get(owner) == nbytes:
                self._committed.pop(owner, None)

    def committed_bytes(
        self, exclude: str | None = None, load: Lease | None = None
    ) -> int:
        """What was promised to others. ``load``: the load the asking request is a part of."""
        with self._lock:
            leased = sum(
                lz.nbytes
                for lz in self._leases
                if lz.kind == Kind.WORKSPACE and lz.owner != exclude and lz is not load
            )
        return leased + self.unmaterialized_bytes(exclude)

    def unmaterialized_bytes(self, exclude: str | None = None) -> int:
        """What the hosts with their own estimate (the LLM runner) report as admitted but not yet allocated."""
        with self._lock:
            sources = [fn for k, fn in self._committed.items() if k != exclude]
        held = 0
        for fn in sources:
            try:
                held += max(0, int(fn()))
            except Exception:  # noqa: BLE001
                logger.warning("committed source failed", exc_info=True)
        return held

    def judge(
        self,
        estimate: int,
        committed: int,
        any_active: bool,
        host: HostAdmission | None = None,
        repeat: bool = False,
        waited_s: float = 0.0,
        *,
        person: bool = False,
        asking: Asking | None = None,
    ) -> Decision:
        """The one admission decision of the process. ``host`` is the arithmetic of a host that owns an
        estimator (the LLM runner's ``MemoryGate``); the default is the ledger's own view. Every host, LLM or
        not, is judged here, so a refusal is counted and worded in one place. ``repeat``: a re-check of a request
        already held, which is not counted again (verdicts count requests, not polls). ``person``: other models may go for
        it (no background work, no load's own test request); ``asking``: who asks, where the request's own
        context is not at hand (the MLX thread)."""
        decision = (host or self.admission()).decide(
            int(estimate), committed, any_active, waited_s
        )
        if decision.refuse and self._settles(decision, waited_s):
            decision = Decision(
                False,
                "memory",
                f"{decision.detail}; freed memory is on its way back",
                idle=True,
                limit_bytes=decision.limit_bytes,
                models=True,
            )
        elif person and decision.refuse:
            decision = self._until_models_go(decision, waited_s, asking)
        kind = "refuse" if decision.refuse else "admit" if decision.admit else "hold"
        with self._lock:
            if not (repeat and kind == "hold"):
                self.verdicts[kind] += 1
            if decision.refuse:
                self.refusals += 1
        return decision

    def model_left(self) -> None:
        """A model has been unloaded; macOS takes its buffers off the process a moment later."""
        self._model_left_at = self._clock()

    def _settles(self, decision: Decision, waited_s: float) -> bool:
        """The limit counts what the process holds. What it holds beyond MLX's live buffers may be freed already: a shortage
        that this could cover is not final for ``SETTLE_S``, counted anew when a model leaves while the request waits."""
        since_a_model_left = self._clock() - self._model_left_at
        if (
            decision.limit_bytes is None
            or min(waited_s, since_a_model_left) >= SETTLE_S
        ):
            return False
        beyond = self._footprint() - self.reclaimable_bytes() - self.active_bytes()
        return 0 < decision.short_bytes <= beyond

    def _until_models_go(
        self, decision: Decision, waited_s: float, asking: Asking | None
    ) -> Decision:
        """A refusal is final only when the request would not fit without the other models either. Else it is held until they
        are gone: the idle ones are unloaded for it (``want_idle_models``), one in use when its requests end, and after
        ``HOLD_MAX_S`` the client is told to come back."""
        short = decision.short_bytes
        now, later, names = self.other_models(asking)
        if short <= 0 or short > now + later:
            return decision
        why = f"{short / GIB:.2f} GiB more must be free, which other models hold ({names})"
        if waited_s < self.HOLD_MAX_S:
            return Decision(
                False,
                "memory",
                why,
                idle=True,
                short_bytes=short,
                limit_bytes=decision.limit_bytes,
                models=True,
            )
        return Decision(
            False,
            "memory_busy",
            f"{why} after waiting {waited_s:.0f} s; retry when they are done",
            refuse=True,
            idle=True,
            busy=True,
            short_bytes=short,
        )

    def would_refuse(
        self,
        estimate: int,
        committed: int,
        any_active: bool,
        host: HostAdmission | None = None,
    ) -> bool:
        """Whether ``judge`` would refuse this estimate now, without counting a verdict (a request that may drop an optional part of its
        estimate asks before it judges). With nothing running, a shortfall releasing our caches cannot cover counts too."""
        gate = host or self.admission()
        d = gate.decide(int(estimate), committed, any_active)
        if d.idle:
            # over what is free even with our caches released
            return d.short_bytes > max(0, int(gate.apc_resident())) + gate.held_bytes()
        return d.refuse

    def pressure_refusal(self, in_flight: int) -> float | None:
        """The pressure ratio when a new generation request must be refused (503) for it, else None: the
        threshold is ``YUNSHU_MEMORY_PRESSURE_REJECT``, and an idle server (``in_flight == 0``) never refuses
        because waiting would not help."""
        threshold = float(settings.get("YUNSHU_MEMORY_PRESSURE_REJECT") or 0.0)
        if threshold <= 0 or in_flight <= 0:
            return None
        pressure = self.pressure()
        limit = self.working_set_bytes()
        if pressure is not None and limit:
            # what goes for a person's request: admission sees to it
            pressure -= (self.yieldable_bytes() + self.other_models(None)[0]) / limit
        return pressure if pressure is not None and pressure >= threshold else None

    def admit(
        self, owner: str, estimate: int, repeat: bool = False, waited_s: float = 0.0
    ) -> Decision:
        """One admission decision for ``estimate`` bytes of transient work by ``owner`` (any non-LLM host).
        Admit, hold (``reason == "memory"``) or refuse (``refuse``): a refusal only when nothing else is
        running and the work cannot fit even alone, exactly the LLM gate's rule."""
        if not settings.get("YUNSHU_MEMORY_ADMISSION") or estimate <= 0:
            return Decision(True)
        load = current_load.get()
        return self.judge(
            estimate,
            self.committed_bytes(load=load),
            self.working(load=load),
            repeat=repeat,
            waited_s=waited_s,
            person=load is None and not background_now(),
        )

    @contextlib.asynccontextmanager
    async def request(self, owner: str, estimate: int):
        """The seam every non-LLM request passes: wait for headroom (reclaiming caches first), hold a workspace
        lease for the request's duration and count it as GPU-busy for the idle timer. A refusal raises
        ``MemoryAdmissionError``; the algorithm never changes with memory (a diffusion decode stays tiled or
        untiled by its shape alone)."""
        lease = None
        wanting = None
        held_logged = False
        held_at = 0.0
        idle_at = None  # first hold with nothing else running
        over = False
        try:
            while True:
                decision = self.admit(
                    owner,
                    estimate,
                    repeat=held_logged,
                    waited_s=0.0 if idle_at is None else self._clock() - idle_at,
                )
                if decision.admit:
                    break
                if decision.refuse and decision.busy:
                    self.busy_refusals += 1
                    raise MemoryBusyError(decision.detail, self.RETRY_AFTER_S)
                if decision.refuse:
                    raise MemoryAdmissionError(decision.detail)
                if not decision.idle:
                    idle_at = None
                elif idle_at is None:
                    idle_at = self._clock()
                if not background_now() and self.let_weights_go():
                    # idle weights that were wired are room for it before anything of ours is dropped
                    await asyncio.sleep(self.HOLD_POLL_S)
                    self.admission().forget()
                    continue
                if not decision.models and await self.areclaim(int(estimate)) > 0:
                    self.admission().forget()
                    continue
                if not held_logged:
                    held_logged = True
                    if not background_now():
                        wanting = PRESENCE.hold()  # background rows give memory up
                    held_at = self._clock()
                    self.holds += 1
                    logger.warning(
                        "Memory admission: %s held (%s)", owner, decision.detail
                    )
                self.want_idle_models(
                    decision, lambda: held_logged, held_s=self._clock() - held_at
                )
                if self._clock() - held_at >= self.HOLD_MAX_S:
                    self.busy_refusals += 1
                    busy = MemoryBusyError(
                        f"{owner} waited {self.HOLD_MAX_S:.0f} s for memory held by running work "
                        f"({decision.detail}); retry in {self.RETRY_AFTER_S} s",
                        self.RETRY_AFTER_S,
                    )
                    self.last_busy_reason, self.last_busy_t = str(busy), time.time()
                    raise busy
                await asyncio.sleep(self.HOLD_POLL_S)
            held_logged = False
            if wanting is not None:
                wanting.leave()
            self.go_for(self.admission(), int(estimate), lambda: not over)
            with self._lock:
                self._admitting += 1
            try:
                await self._make_room(int(estimate))
                lease = self.reserve(owner, Kind.WORKSPACE, estimate)
            finally:
                with self._lock:
                    self._admitting -= 1
            with self.activity():
                try:
                    yield lease
                finally:
                    # before the scope closes: the idle schedule arms only when no workspace lease is left
                    lease.release()
        finally:
            over = True
            if wanting is not None:
                wanting.leave()
            if lease is not None:
                lease.release()

    def want_idle_models(
        self,
        decision: Decision,
        waits: Callable[[], bool],
        *,
        gate: HostAdmission | None = None,
        background: bool = False,
        held_s: float = 0.0,
        asking: Asking | None = None,
    ) -> None:
        """A request is held. Models nobody uses are unloaded for it: at once if nothing of ours runs, else it would be
        refused; beside running work after ``IDLE_WAIT_S``, if they are enough, for that work may take minutes. ``waits``:
        whether the request still does."""
        if background or background_now():
            return
        short = decision.short_bytes
        if short <= 0 or not (
            decision.idle
            or (held_s >= IDLE_WAIT_S and self.other_models(asking)[0] >= short)
        ):
            return
        if self.let_weights_go():
            return  # idle weights that were wired are room for it first: a little compressed is better than a model gone
        # a part of the model that goes may have been counted as room already; not under the ceiling, which counts all of it
        ours = (gate or self.admission()).perhaps_ours()
        sure = short + (0 if decision.limit_bytes is not None else ours)
        self.unload_idle_models(lambda: sure if waits() else 0, short)

    def go_for(
        self,
        gate: HostAdmission,
        estimate: int,
        lives: Callable[[], bool],
        *,
        committed: int | None = None,
        background: bool = False,
    ) -> None:
        """A request has just been admitted. What it needs may be there only by compressing our own idle model, and then
        the next chat with that model waits for it to come back. So idle models of which most is missing are unloaded
        instead, while the request already runs, and of the others it is noted that they may be slow at first. Nothing
        happens for a small amount. (While a leased job runs our models stay wired, and nothing is missing here.)"""
        if background or background_now():
            return
        missing = gate.missing_without_ours(
            int(estimate * (1 + ESTIMATE_MARGIN))
            + (
                self.committed_bytes(load=current_load.get())
                if committed is None
                else committed
            )
        )
        if missing >= COMPRESS_FREELY_BYTES:
            self.unload_idle_models(lambda: missing if lives() else 0, None)

    async def _make_room(self, estimate: int) -> None:
        """Admission counts evictable caches as room; before the work runs they are given back if the room beyond
        them is short (a prefix cache is released by its own policy only when an LLM prefill needs it)."""
        core = self.ceiling_free()
        need = int(estimate * (1 + ESTIMATE_MARGIN))
        if core is not None and core < need:
            await self.areclaim(need - core)

    async def areclaim(self, want: int) -> int:
        """:meth:`reclaim` on the MLX thread (the caches belong to it)."""
        from .mlx_executor import get_mlx_executor

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(get_mlx_executor(), self.reclaim, want)

    def note_interactive_grant(self, nbytes: int) -> None:
        """An interactive request was admitted with ``nbytes``: its conversation's next turn will need about as much."""
        now = self._clock()
        with self._lock:
            self._grants = [g for g in self._grants if g[1] > nbytes]
            self._grants.append((now, nbytes))

    def note_reply(self, owner: str, prompt_tokens: int, *, goes_on: bool) -> None:
        """An interactive reply of ``owner`` has ended. ``goes_on``: it called tools, so the client sends the next turn when
        they are done. The reply answers the turn before it, taken to be the longest one not longer than itself."""
        now = self._clock()
        with self._lock:
            turns = self._agent_turns.get(owner, [])
            turns = [t for t in turns if t[0] > now - AGENT_TURN_S]
            before = max(
                (t for t in turns if t[1] <= prompt_tokens),
                key=lambda t: t[1],
                default=None,
            )
            if before is not None:
                turns.remove(before)
            if goes_on:
                turns.append((now, prompt_tokens))
            self._agent_turns[owner] = turns

    def expected_back_s(self, owner: str) -> float:
        """For how long yet an agent's next turn is expected at ``owner``; 0: none is."""
        with self._lock:
            last = max((t[0] for t in self._agent_turns.get(owner, ())), default=None)
        return 0.0 if last is None else max(0.0, last + AGENT_TURN_S - self._clock())

    def standing_reserve(self) -> int:
        """The largest interactive grant of a conversation that may still go on (``YUNSHU_APC_CONVERSATION_IDLE_S``):
        background work leaves room for its next turn."""
        since = self._clock() - float(settings.get("YUNSHU_APC_CONVERSATION_IDLE_S"))
        with self._lock:
            self._grants = [g for g in self._grants if g[0] > since]
            largest = max((n for _, n in self._grants), default=0)
        return int(largest * (1 + ESTIMATE_MARGIN))

    def background_room(self, *, standing: bool = True) -> int:
        """Bytes a job outside the server may be granted now; 0 when the host cannot be read. Our caches are not counted
        as room: they belong to the user's conversations. ``standing``: leave room for a conversation's next turn."""
        gate = self.admission()
        # before the reading: what leaves the promises meanwhile is then in it
        taken = (
            gate.reserve
            + self.committed_bytes()
            + (self.standing_reserve() if standing else 0)
            + gate.external_promise()
        )
        host = gate.host()
        if host is None:
            return 0
        return max(0, host.room(squeeze=False) + self.reclaimable_bytes() - taken)

    def keep_weights(self, loaded: bool, beside_job: bool) -> None:
        """The gateway's tick: whether idle weights stay wired. ``beside_job``: a job outside the server holds memory, and what
        is not wired would be compressed for it, so they stay whatever the room is."""
        self._beside_job = beside_job
        # asked in any case: it remembers what it saw
        room = self.weights_may_stay_wired()
        self.idle().protect(loaded and (beside_job or room))

    def weights_may_stay_wired(self) -> bool:
        """Whether this Mac has room to spare for idle weights that stay wired. Not on a Mac under pressure or one that swaps,
        and not with less than the reserve really free (twice that to begin). Released weights come back into the
        reading as room that macOS could take, so after a release by this rule it does not begin again for ``WEIGHTS_REST_S``:
        each change is a call on the MLX thread that an arriving request waits for."""
        gate = self.admission()
        host = gate.host()
        now = self._clock()
        calm = host is not None and gate.reserve > 0 and not gate.strained(host)
        if calm:
            assert host is not None
            free = host.room(squeeze=False) + self.reclaimable_bytes()
            calm = free >= gate.reserve * (1 if self._weights_kept else 2)
        if self._weights_kept and not calm:
            self._weights_off_until = now + WEIGHTS_REST_S
        self._weights_kept = calm and now >= self._weights_off_until
        return self._weights_kept

    def let_weights_go(self) -> bool:
        """Somebody needs room, a load or a request: weights that are wired only because there was some are released. True while
        what was released is not in the reading yet: until then nothing else should go for it, no model of ours first."""
        now = self._clock()
        if not self._beside_job:
            self._weights_off_until = max(self._weights_off_until, now + WEIGHTS_OFF_S)
            self._weights_kept = False
            if self.idle().let_go():
                self._unwired_at = now + UNWIRE_S
        return now < self._unwired_at

    def reserve_left(self) -> float:
        """How much of what is kept free for macOS is really free now, no promise counted: 1.0 all of it or more. 1.0 too when
        the host cannot be read: nothing is ended on a guess."""
        gate = self.admission()
        gate.forget()
        host = gate.host()
        if host is None or gate.reserve <= 0:
            return 1.0
        free = host.room(squeeze=False) + self.reclaimable_bytes()
        return min(1.0, free / gate.reserve)

    def reply_shortfall(self, nbytes: int, scope: Any) -> int:
        """What would still be missing for a reply of ``nbytes`` with every other model gone: the models ``scope`` holds do not
        fit together with it. Other requests' work does not count, it ends."""
        host = self.admission()
        host.forget()
        free = host.available()
        if free is None or not settings.get("YUNSHU_MEMORY_ADMISSION"):
            return 0
        now, later, _ = self.other_models((None, scope))
        return max(0, nbytes - free - self.evictable_bytes() - now - later)

    def load_shortfall(self, nbytes: int, *, keep_ours: bool = False) -> int:
        """Bytes missing now for ``nbytes`` of weights: what is free (this Mac's memory, our freed buffers, the working
        set), minus what is promised to other requests, minus the reserve while anything of ours works. 0: it fits, or
        the host cannot be read. ``keep_ours``: without compressing our own idle models."""
        if not settings.get("YUNSHU_MEMORY_ADMISSION"):
            return 0
        host = self.admission()
        host.forget()
        keep = host.reserve if self.working() else 0
        need = int(nbytes) + keep + self.committed_bytes()
        if keep_ours:
            return host.missing_without_ours(need)
        free = host.available()
        return 0 if free is None else max(0, need - free)

    def coming_bytes(self) -> int:
        """Bytes the caches have given back that are still on their way."""
        with self._lock:
            sources = [s for s in self._sources.values() if s.coming is not None]
        total = 0
        for src in sources:
            with contextlib.suppress(Exception):
                assert src.coming is not None
                total += int(src.coming())
        return total

    async def areclaim_over(self, threshold: float | None) -> int:
        """Ask the caches for the overshoot, judged on the MLX thread just before asking (a prefill step may have
        run, and shed, while this waited for it)."""
        from .mlx_executor import get_mlx_executor

        def ask() -> int:
            short = self.over_bytes(threshold)
            return self.reclaim(short) if short > 0 else 0

        return await asyncio.get_running_loop().run_in_executor(get_mlx_executor(), ask)

    def reclaim(self, want: int) -> int:
        """Ask the registered caches, cheapest first, until ``want`` bytes came back; the bytes freed. MLX thread."""
        with self._lock:
            order = sorted(
                (src for src in self._sources.values() if src.reclaim is not None),
                key=lambda src: src.order,
            )
        freed = 0
        for src in order:
            if freed >= want:
                break
            try:
                assert src.reclaim is not None
                freed += int(src.reclaim(want - freed))
            except Exception:  # noqa: BLE001
                logger.debug("ledger reclaim failed", exc_info=True)
        return freed

    # --------------------------------------------------- eviction policy
    def over_bytes(self, threshold: float | None = None) -> int:
        """How far the active memory is above the lowest limit ``over_limit`` judges (0 when under them all)."""
        limits = [float(self.budget_bytes)] if self.budget_bytes else []
        working = self.working_set_bytes() if threshold else None
        if threshold and working:
            limits.append(threshold * working)
        if not limits:
            return 0
        return max(0, int(self.active_bytes() - min(limits)))

    def over_limit(self, threshold: float | None = None) -> str | None:
        """Why the process is over its memory limits, or None: active memory above the residency budget, or the
        working-set pressure at/above ``threshold``."""
        active = self.active_bytes()
        if self.budget_bytes and active > self.budget_bytes:
            return f"active {active / GIB:.1f} GiB over the {self.budget_bytes / GIB:.1f} GiB budget"
        if threshold:
            limit = self.working_set_bytes()
            if limit and active / limit >= threshold:
                return f"{active / limit:.0%} of the {limit / GIB:.1f} GiB working set (threshold {threshold:.0%})"
        return None

    async def enforce(
        self,
        evictor: Evictor,
        *,
        threshold: float | None = None,
        exclude: str | None = None,
    ) -> list[str]:
        """The one eviction trigger: while the process is over a limit, give the caches back, and if that is not
        enough unload least-recently-used idle models
        (never ``exclude``, the model just loaded; never the only loaded model on a poll, whose requests run
        on). Returns the evicted ids."""
        evicted: list[str] = []
        for _ in range(self.MAX_EVICTIONS_PER_PASS):
            why = self.over_limit(threshold)
            if why is None:
                break
            # a cache is cheap to rebuild (and is on the SSD), a model is not
            freed = await self.areclaim_over(threshold)
            if freed > 0 or self.coming_bytes() > 0:
                if freed > 0:
                    logger.info("Gave %.1f GiB of caches back (%s)", freed / GIB, why)
                if exclude is None:
                    break  # the poll judges again next pass: what the SSD writer holds is not free yet
                # after a load the caller waits: give the writer a moment before a model is chosen
                for _ in range(int(RECLAIM_WAIT_S / 0.25)):
                    if not self.coming_bytes():
                        break
                    await asyncio.sleep(0.25)
                why = self.over_limit(threshold)
                if why is None:
                    break
            if exclude is None and evictor.loaded_evictable() <= 1:
                logger.warning(
                    "Memory limit exceeded (%s) with at most one model loaded: nothing to evict, requests are not cancelled",
                    why,
                )
                break
            victim = await evictor.evict_lru(exclude)
            if victim is None:
                break
            logger.warning("Evicted '%s' (%s)", victim, why)
            evicted.append(victim)
            self.enforcements += 1
        return evicted

    # ----------------------------------------------------------- idle
    def add_busy_source(self, source: Callable[[], bool]) -> int:
        """Register a host's ``busy()`` (the LLM runner); returns the token for :meth:`remove_busy_source`."""
        with self._lock:
            token = id(source) ^ len(self._busy_sources)
            while token in self._busy_sources:
                token += 1
            self._busy_sources[token] = source
            return token

    def remove_busy_source(self, token: int) -> None:
        with self._lock:
            self._busy_sources.pop(token, None)

    def register_running_source(self, owner: str, running: Callable[[], bool]) -> None:
        """A host with its own queue reports whether it has work in progress (queued requests do not count)."""
        with self._lock:
            self._running_sources[owner] = running

    def unregister_running_source(self, owner: str) -> None:
        with self._lock:
            self._running_sources.pop(owner, None)

    def register_yieldable(self, owner: str, nbytes: Callable[[], int]) -> None:
        """Memory held by work that gives it up for an interactive request (background rows): it never makes one be
        refused."""
        with self._lock:
            self._yieldable[owner] = nbytes

    def unregister_yieldable(self, owner: str) -> None:
        with self._lock:
            self._yieldable.pop(owner, None)

    def yieldable_bytes(self) -> int:
        with self._lock:
            sources = list(self._yieldable.values())
        return sum(max(0, int(fn())) for fn in sources)

    def working(self, exclude: str | None = None, load: Lease | None = None) -> bool:
        """The one definition of work in progress for admission: something but ``exclude`` is executing or is being
        loaded (but ``load``, of which the asking request is a part) or is being
        admitted right now. A request held for memory is not (two hosts that each hold one would wait for each other).
        :meth:`busy` is only for the idle trim."""
        with self._lock:
            if (
                self._scopes > 0
                or self._admitting > 0
                or any(
                    lz.kind == Kind.WORKSPACE and lz.owner != exclude and lz is not load
                    for lz in self._leases
                )
            ):
                return True
            sources = [s for k, s in self._running_sources.items() if k != exclude]
        return any(_safe_busy(s) for s in sources)

    def busy(self, exclude: str | None = None, but: int | None = None) -> bool:
        """True while any host is working: an open :meth:`activity` scope, a workspace lease of someone else, or
        a registered runner that says it is."""
        with self._lock:
            if self._scopes > 0:
                return True
            if any(
                lz.kind == Kind.WORKSPACE and lz.owner != exclude for lz in self._leases
            ):
                return True
            sources = [s for k, s in self._busy_sources.items() if k != but]
        return any(_safe_busy(s) for s in sources)

    def idle(self) -> IdleMemory:
        """The one idle-return timer of the process (collect cycle garbage, then release the buffer pool)."""
        with self._lock:
            if self._idle is None:
                submit = self._submit
                if submit is None:
                    from .mlx_executor import get_mlx_executor

                    def submit(fn):  # noqa: E306
                        return get_mlx_executor().submit(fn)

                self._idle = IdleMemory(submit, self.busy, has_weights=self.has_weights)
            return self._idle

    def register_idle_releaser(
        self, owner: str, release: Callable[[], int | None]
    ) -> None:
        """The engine-level idle service: every engine (LLM runner, image, speech, embedding ...) registers what it keeps for
        its next request only; the one idle trim runs it with the others, before the allocator pool is returned, counted per
        owner in :meth:`IdleMemory.counters`."""
        self.idle().register_releaser(owner, release)

    def unregister_idle_releaser(self, owner: str) -> None:
        """Never creates the idle service: a ledger that has none (or is closing) has nothing to unregister."""
        with self._lock:
            idle = self._idle
        if idle is not None:
            idle.unregister_releaser(owner)

    @contextlib.contextmanager
    def activity(self) -> Iterator[None]:
        """A unit of GPU work of a host that has no runner (image, speech, embedding ...): cancels the pending idle
        stages while it runs and starts the idle schedule when the process has nothing left."""
        with self._lock:
            self._scopes += 1
        self.idle().activity()
        try:
            with gpu_work():
                yield
        finally:
            with self._lock:
                self._scopes = max(0, self._scopes - 1)
            self.drained()

    def drained(self) -> None:
        """A host finished work: arm the idle schedule when no host is busy."""
        if not self.busy():
            self.idle().drained()

    def close(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, None
        if idle is not None:
            idle.close()


def _safe_busy(source: Callable[[], bool]) -> bool:
    try:
        return bool(source())
    except Exception:  # noqa: BLE001
        return False


def _mlx_active() -> int:
    import mlx.core as mx

    return int(mx.get_active_memory())


def _physical_bytes() -> int:
    # not from apc_manager: that imports all of mlx-vlm, here on the gateway's tick while a model may be loading
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


_ledger: MemoryLedger | None = None
_ledger_lock = threading.Lock()


def get_ledger() -> MemoryLedger:
    global _ledger
    if _ledger is None:
        with _ledger_lock:
            if _ledger is None:
                _ledger = MemoryLedger()
    return _ledger


def reset_ledger() -> None:
    """Drop the process ledger (tests, and a server re-init); its idle timer is cancelled."""
    global _ledger
    with _ledger_lock:
        old, _ledger = _ledger, None
    if old is not None:
        old.close()
