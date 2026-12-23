"""The server's side of external job leases: the one loop that shows ``ExternalJobs`` what the host looks like.

A job (``yunshu_engine/external_jobs.py``) is background work. While an interactive request is served its GPU work is
stopped; when such a request is held for memory, external jobs are ended first, newest first, before any background row.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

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


def any_request() -> bool:
    return bool(
        registry.active()
        or modality_metrics.ledger.active_calls()
        or get_request_tracker().all_active()
    )


def look(ledger: MemoryLedger) -> Host:
    """The host as background work may use it now."""
    return Host(
        room=ledger.background_room(),
        interactive=PRESENCE.interactive_present(),
        any_request=any_request(),
    )


class LeaseLoop:
    def __init__(self, jobs: ExternalJobs, ledger: MemoryLedger) -> None:
        self.jobs, self.ledger = jobs, ledger
        self._wake: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def start(self) -> asyncio.Task:
        self._loop, self._wake = asyncio.get_running_loop(), asyncio.Event()
        HostAdmission.external_promise = staticmethod(self.jobs.promised_bytes)
        self.ledger.register_running_source(OWNER, self.jobs.holding)
        PRESENCE.external_holds = self.jobs.holding
        registry.add_listener(self.wake)  # an arriving request stops GPU jobs at once
        return asyncio.create_task(self._run(), name="yunshu-job-leases")

    def wake(self) -> None:
        if self._loop is not None and self._wake is not None:
            with contextlib.suppress(
                RuntimeError
            ):  # the loop has closed: the server stops
                self._loop.call_soon_threadsafe(self._wake.set)

    def look(self) -> Host:
        return look(self.ledger)

    def most_bytes(self) -> int | None:
        """The largest job this Mac could ever hold beside nothing else; None when the host cannot be read."""
        gate = self.ledger.admission()
        host = gate.host()
        return None if host is None else max(0, host.total - gate.reserve)

    def step(self) -> None:
        """One look at the host and what follows from it (worker thread: it runs ``ps``)."""
        self.jobs.tick(look(self.ledger))
        if (
            PRESENCE.memory_wanted()
            and self.jobs.holding()
            and not self.jobs.revoking()
        ):
            self.jobs.revoke_newest("an interactive request needs the memory")
            self.ledger.admission().forget()

    async def _run(self) -> None:
        assert self._wake is not None
        while True:
            quick = PRESENCE.memory_wanted() and self.jobs.holding()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._wake.wait(), REVOKE_TICK_S if quick else TICK_S
                )
            self._wake.clear()
            if not self.jobs.active():
                self.jobs.note(PRESENCE.interactive_present(), any_request())
                continue
            try:
                await asyncio.to_thread(self.step)
            except Exception:  # noqa: BLE001 - a failed look must not end the loop: jobs would stay stopped
                logger.warning("job lease step failed", exc_info=True)

    def stop(self) -> None:
        """No job may stay stopped without a server to continue it."""
        self._loop = None
        self.jobs.close()
        self.ledger.unregister_running_source(OWNER)
        PRESENCE.external_holds = lambda: False
        HostAdmission.external_promise = staticmethod(lambda: 0)


def build() -> LeaseLoop:
    return LeaseLoop(ExternalJobs(paths.home() / "job-leases.json"), get_ledger())
