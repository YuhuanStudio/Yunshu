"""The server's side of external job leases: the one loop that shows ``ExternalJobs`` what the host looks like.

A job (``yunshu_engine/external_jobs.py``) is background work. While an interactive request is served its GPU work is
stopped; when such a request is held for memory, external jobs are ended first, newest first, before any background row.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from typing import Any

from yunshu_common.background import FailedTicks
from yunshu_engine import paths
from yunshu_engine.external_jobs import ExternalJobs, Host
from yunshu_engine.memory_admission import HostAdmission
from yunshu_engine.memory_ledger import MemoryLedger, get_ledger
from yunshu_engine.request_tracker import get_request_tracker
from yunshu_engine.serving.work_scheduler import PRESENCE

from . import modality_metrics
from .x_yunshu import registry

logger = logging.getLogger(__name__)

OWNER = "external-jobs"
TICK_S = 2.0
# while a request waits for a job's memory
REVOKE_TICK_S = 0.25
# while a job takes memory: one that loads a model grows by 10 GB in a second
GROW_TICK_S = 0.5
# background work without progress for this long is reported (lead/DESIGN_WORKSTATION_CORE.md, decision 2)
LONG_WAIT_S = 3600.0
REPORT_S = 60.0


def any_request() -> bool:
    return bool(
        registry.active()
        or modality_metrics.ledger.active_calls()
        or get_request_tracker().all_active()
    )


def long_waits(jobs: ExternalJobs) -> list[dict[str, Any]]:
    """Background work that has made no progress for ``LONG_WAIT_S``: it gives way to the user without a bound, so a wait
    this long has to be visible. Jobs outside the server that wait for their grant or are stopped, and background
    requests that wait for their first token or their next one."""
    found: list[tuple[str, str, str | None, float, str]] = []
    now = time.time()
    for lease in jobs.leases():
        since = lease.waits_since()
        if since is not None and now - since >= LONG_WAIT_S:
            why = "stopped while requests are served" if lease.stopped else lease.reason
            found.append(("job", lease.id, lease.label, now - since, why))
    now = time.perf_counter()
    for info in registry.active():
        if not info.work.background:
            continue
        st = info.stats
        since = max(info.arrived, getattr(st, "t_last", 0.0) or 0.0)
        if now - since >= LONG_WAIT_S:
            why = (
                getattr(st, "queue_detail", None) or "paused while requests are served"
            )
            found.append(("request", info.request_id, info.model, now - since, why))
    return [
        {"kind": k, "id": i, "label": label, "waited_s": round(waited), "reason": why}
        for k, i, label, waited, why in found
    ]


class LeaseLoop:
    def __init__(
        self,
        jobs: ExternalJobs,
        ledger: MemoryLedger,
        off: Callable[[], bool] = lambda: False,
        loaded: Callable[[], bool] = lambda: True,
    ) -> None:
        self.jobs, self.ledger = jobs, ledger
        self._off = off
        self._loaded = loaded  # a model is in memory
        self._reported: set[str] = set()
        self._report_at = 0.0
        self._wake: asyncio.Event | None = None
        self._due = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tick_failed = FailedTicks(logger, "a job-lease tick")
        self._step_failed = FailedTicks(logger, "the job-lease step")
        self._report_failed = FailedTicks(logger, "the report of long waits")
        self._give_way_failed = FailedTicks(logger, "making job leases give way")

    def start(self) -> asyncio.Task:
        self._loop, self._wake = asyncio.get_running_loop(), asyncio.Event()
        HostAdmission.external_promise = staticmethod(self.jobs.promised_bytes)
        self.ledger.register_running_source(OWNER, self.jobs.holding)
        PRESENCE.external_holds = self.jobs.holding
        # an arriving request stops GPU jobs at once. The registry hears of it before its class layer has counted it,
        # so the loop is woken by the count as well
        registry.add_listener(self.wake)
        PRESENCE.on_arrival = self.wake
        return asyncio.create_task(self._run(), name="yunshu-job-leases")

    def look_now(self) -> None:
        """The next look is due: a job has asked, or its client has done something with it."""
        self._due = True
        self.wake()

    def wake(self) -> None:
        """A request came or went."""
        if self._loop is not None and self._wake is not None:
            with contextlib.suppress(
                RuntimeError
            ):  # the loop has closed: the server stops
                self._loop.call_soon_threadsafe(self._wake.set)

    def served(self) -> tuple[bool, bool]:
        """Whether an interactive request, and any request, is being served now."""
        if self._off():
            # what arrives is refused (503); counted as served it would stop the job it was refused for
            return False, False
        return PRESENCE.interactive_present(), any_request()

    def look(self) -> Host:
        """The host as background work may use it now."""

        def room() -> int:
            self.ledger.admission().forget()
            # with serving off there is no next turn to keep room for
            return self.ledger.background_room(standing=not self._off())

        interactive, any_one = self.served()
        return Host(
            room=room,
            interactive=interactive,
            any_request=any_one,
            reserve_left=self.ledger.reserve_left,
        )

    def most_bytes(self) -> int | None:
        """The largest job this Mac could ever hold beside nothing else; None when the host cannot be read."""
        gate = self.ledger.admission()
        host = gate.host()
        return None if host is None else max(0, host.total - gate.reserve)

    def step(self) -> None:
        """One look at the host and what follows from it (worker thread: it may run ``footprint``)."""
        self.jobs.tick(self.look())
        if (
            PRESENCE.memory_wanted()
            and self.jobs.holding()
            and not self.jobs.revoking()
        ):
            self.jobs.revoke_newest("an interactive request needs the memory")
            self.ledger.admission().forget()
        self._protect()

    def _protect(self) -> None:
        """Our idle models stay wired while the Mac has room, and while a job holds memory beside them."""
        self.ledger.keep_weights(self._loaded(), beside_job=self.jobs.holding())

    def report(self) -> None:
        """One log line for each long wait, when it becomes one."""
        now = time.monotonic()
        if now - self._report_at < REPORT_S:
            return
        self._report_at = now
        waits = long_waits(self.jobs)
        for w in waits:
            if w["id"] not in self._reported:
                logger.warning(
                    "Background %s %s (%s) has waited %.1f h: %s",
                    w["kind"],
                    w["id"],
                    w["label"],
                    w["waited_s"] / 3600,
                    w["reason"],
                )
        self._reported = {w["id"] for w in waits}

    async def _run(self) -> None:
        assert self._wake is not None
        looked = time.monotonic()
        while True:
            try:
                looked = await self._tick(looked)
            except Exception:  # noqa: BLE001 - whatever a tick met, the leases live as long as the server
                self._tick_failed()
                await asyncio.sleep(TICK_S)

    async def _tick(self, looked: float) -> float:
        """One wait and one look; returns when the last look was."""
        assert self._wake is not None
        quick = PRESENCE.memory_wanted() and self.jobs.holding()
        left = looked + (
            REVOKE_TICK_S
            if quick
            else min(TICK_S, GROW_TICK_S)
            if self.jobs.growing()
            else TICK_S
        )
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._wake.wait(), max(0.0, left - time.monotonic()))
        self._wake.clear()
        try:
            self.report()
        except Exception:  # noqa: BLE001 - the report must not keep the jobs from their look
            self._report_failed()
        if not self.jobs.active():
            self.jobs.note(*self.served())
            self._protect()
            return time.monotonic()
        due, self._due = self._due, False
        if time.monotonic() < left and not due and not PRESENCE.memory_wanted():
            # a request came or went: the jobs give way at once; they were measured a moment ago
            try:
                await asyncio.to_thread(self.jobs.give_way, self.look())
            except Exception:  # noqa: BLE001
                self._give_way_failed()
            return looked
        looked = time.monotonic()
        try:
            await asyncio.to_thread(self.step)
        except Exception:  # noqa: BLE001 - jobs would stay stopped
            self._step_failed()
        return looked

    def stop(self) -> None:
        """No job may stay stopped without a server to continue it."""
        self._loop = None
        self.jobs.close()
        self.ledger.idle().protect(False)
        self.ledger.unregister_running_source(OWNER)
        PRESENCE.external_holds = lambda: False
        PRESENCE.on_arrival = lambda: None
        HostAdmission.external_promise = staticmethod(lambda: 0)


def build(manager: Any = None) -> LeaseLoop:
    """``manager``: the model manager, whose maintenance pause gives the machine to the jobs once every model is out."""

    def off() -> bool:
        return (
            manager is not None
            and manager.paused is not None
            and manager.loaded_count == 0
        )

    jobs = ExternalJobs(paths.home() / "job-leases.json")
    return LeaseLoop(
        jobs,
        get_ledger(),
        off,
        lambda: manager is None or manager.loaded_count > 0,
    )
