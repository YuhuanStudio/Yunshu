"""The path-agnostic half of a serving runner: the slice loop on the one MLX thread.

A host owns what every execution path needs and none of what only one needs: the lock and the ``_driving`` flag that
keep at most one slice queued on the executor, the slice itself (timed into ``busy_meter``, the wired-limit hold, the
crash handler that fails every waiting consumer rather than letting the slice die silently), the resubmit-or-drained
tail, and the busy source the process memory ledger reads. What a slice DOES (admission, prefix wait, the round
driver's step, decode stores) and what "has work" means is the subclass's: ``_drive_slice_body`` runs the work and ends
with ``_after_slice``; ``_has_work`` names the queues; ``_fail_all`` detaches and fails them.

Every host instance owns its state (nothing here is a class attribute): two loaded models are two hosts, each with its own
lock, driving flag and meter, taking turns on the shared executor thread.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from typing import Any

from . import engagement, fallbacks
from .memory_ledger import get_ledger
from .serving.busy_time import BusyMeter

logger = logging.getLogger(__name__)


class SliceHost:
    """Slice loop, busy meter, idle memory and wired hold of one runner."""

    #: how long a runner whose slice found nothing it may run (every request held or paused) leaves the MLX thread
    #: to the others before it looks again; the slice says so with ``_resting``
    REST_S = 0.02

    def __init__(self, executor: Any = None, *, model: Any = None):
        # The serialized MLX executor the slices run on (None: the caller drives slices inline).
        self._executor = executor
        # the model whose size decides the wired-limit hold
        self.model = model
        self._lock = threading.Lock()
        self._driving = False
        self._resting = False
        self._rest: threading.Timer | None = None
        self.clear_on_idle = False
        # The process memory ledger: one busy flag over every host and the one idle-return timer.
        self.ledger = get_ledger()
        _self_ref = weakref.WeakMethod(self.busy)
        self._busy_token = self.ledger.add_busy_source(
            lambda: bool((fn := _self_ref()) and fn())
        )
        # GPU-busy seconds of every executor slice (``/v1/yunshu/status`` and ``/metrics`` report the cumulative counter).
        self.busy_meter = BusyMeter()

    # -- what a subclass supplies -----------------------------------------------------------------

    def _has_work(self) -> bool:
        """Queued or running work (the lock is held)."""
        raise NotImplementedError

    def _fail_all(self, exc: BaseException) -> None:
        """Detach all work, clear ``_driving`` and give every consumer a terminal (``exc``)."""
        raise NotImplementedError

    def _drive_slice_body(self, resubmit: bool) -> None:
        """The work of one slice; ends with ``self._after_slice(resubmit)``."""
        raise NotImplementedError

    # -- the loop ----------------------------------------------------------------------------------

    def busy(self) -> bool:
        with self._lock:
            return bool(self._has_work() or self._driving)

    def _claim_slice_locked(self) -> bool:
        """With the lock held after queueing work: True when the caller must now schedule the slice (none is queued
        or running, and there is an executor to run it)."""
        if self._executor is None or self._driving:
            return False
        self._driving = True
        return True

    def _schedule(self) -> None:
        if not self.__dict__.pop("_resting", False):
            self._submit_slice()
            return
        with self._lock:
            rest = threading.Timer(self.REST_S, self._wake)
            self._rest = rest
        rest.daemon = True
        rest.start()

    def _wake(self) -> None:
        """End a rest (its timer, or a new request): exactly one of them queues the next slice."""
        with self._lock:
            rest, self._rest = self.__dict__.get("_rest"), None
        if rest is not None:
            rest.cancel()
            self._submit_slice()

    def _submit_slice(self) -> None:
        try:
            self._executor.submit(self._drive_slice)
        except Exception as exc:
            logger.exception("batch runner could not schedule a slice")
            # first: consumers wait for a terminal; the counter must not be able to skip it
            self._fail_all(exc)
            with contextlib.suppress(Exception):
                fallbacks.record("runner_schedule_failed", repr(exc))

    def _drive_slice(self, resubmit: bool = True) -> None:
        """One scheduling slice on the MLX thread, timed into ``busy_meter``."""
        try:
            with self.busy_meter.span():
                # every slice: a request queued as the last one ended had its hold released by that slice
                with contextlib.suppress(Exception):
                    self.ledger.idle().keep_awake()
                self._hold_wired_limit()
                self._drive_slice_body(resubmit)
        except Exception as exc:
            # Anything that escapes the body's own handler (wired probe, meter) would die silently on
            # the executor thread with ``_driving`` still set and every consumer waiting for a terminal.
            logger.exception(
                "batch runner slice crashed outside its handler; failing all requests"
            )
            self._fail_all(exc)
            with contextlib.suppress(Exception):
                self.ledger.drained()  # nothing left: the sleep assertion and the idle timers
            with contextlib.suppress(Exception):
                fallbacks.record("runner_slice_crashed", repr(exc))
            if not resubmit:
                raise

    def _after_slice(self, resubmit: bool) -> None:
        """The tail of a slice: queue the next one while work remains, else release the thread and report drained."""
        if not resubmit:
            return
        with self._lock:
            if self._has_work():
                again = True
            else:
                self._driving = False
                again = False
        if again:
            self._schedule()
        else:
            self._drained()

    def _hold_wired_limit(self) -> None:
        """Every model generates under the raised wired limit, held until the idle trim (parity row 74:
        the wired-limit scope the removed single-request generator used per call).

        SPEC-49 outcome 3, measured 2026-12-16 (S49 AB, Qwen4-35B-A3B-oQ4e-mtp): a follow-up after
        ~1 s+ idle costs 0.40 s TTFT without the hold and 0.066 s with it — the hold pays for itself
        below half the working set too, so it is no longer gated on the model's size. The idle beat
        does not raise it either (its raise collided with admission: 19 of 20 arrivals at 1.05 s
        waited ~0.45 s). The first request after a trim pays the raise inside its own slice — the
        contract this row has carried for large models since November."""
        if getattr(self, "_wired_sized", None) is None:
            from .idle_memory import wired_wanted

            # the sizing log stays; the verdict is informational now (the hold is universal)
            wired_wanted(self.model)
            self._wired_sized = True
        from .idle_memory import hold_wired_for_generation

        try:
            hold_wired_for_generation("generation (weights resident between turns)")
            engagement.count("wired_limit_generation")
        except Exception as exc:  # noqa: BLE001
            # counted each time, warned once per process, as text: a log record that keeps the exception keeps
            # its traceback, and with it this runner, the engine and the weights
            fallbacks.record("wired_hold_failed", repr(exc))

    def _drained(self) -> None:
        if self._executor is not None:
            self.ledger.drained()
        if self.clear_on_idle:
            # Large models: release the buffer pool once everything drains
            # (clearing under active batches would only force reallocation). Up to
            # YUNSHU_PREFILL_BUFFER_CACHE_GB stays: the next request's cache restore
            # reuses it (a cleared pool costs ~45 ms per 32K-token cache copy).
            with contextlib.suppress(Exception):
                from .kernels import buffer_cache

                buffer_cache.clear_if_over()  # syncs itself before a clear
