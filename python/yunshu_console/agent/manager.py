"""Agent sessions: creation, the ordered event log, fan-out to every device watching, and approvals.

One ``Session`` is one harness subprocess working in one project. Events (normalized, ``events.py``) are appended to the
session's log with a sequence number and pushed to every subscriber, so a second device that opens the session replays the
log and then follows live; a pending approval can be answered, and the session cancelled, from any of them.
"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
import shutil
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from yunshu_common import process_group

from . import events, lease, orphans
from .harness import (
    MODES,
    Adapter,
    Detection,
    HarnessError,
    HarnessProcess,
    SessionSpec,
)
from .workspace import resolve_project

MAX_EVENTS = 20_000
# of the text and media one session's log keeps: one event can hold a whole file
MAX_LOG_BYTES = 128 * 1024 * 1024
MAX_SESSIONS = 8
# per watcher: events not yet sent, and watchers per session; a reader that falls behind is ended and resumes by seq
MAX_QUEUED = 1000
MAX_SUBSCRIBERS = 16


def _check_mode(adapter: Adapter, mode: str) -> None:
    if mode not in MODES or mode not in getattr(adapter, "modes", ("build",)):
        raise HarnessError(f"This agent has no {mode} mode.")


def _size(value: Any) -> int:
    """Roughly what a value holds: the length of its strings."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(map(_size, value.values()))
    if isinstance(value, list):
        return sum(map(_size, value))
    return 8


@dataclass
class Session:
    id: str
    spec: SessionSpec
    created: float = field(default_factory=time.time)
    state: str = "starting"
    log: list[dict[str, Any]] = field(default_factory=list)
    subscribers: dict[asyncio.Queue[dict[str, Any] | None], None] = field(
        default_factory=dict
    )  # oldest first
    pending: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )  # approval id -> approval event
    process: HarnessProcess | None = None
    group_watch: asyncio.Task[None] | None = None
    error: str | None = None
    log_bytes: int = 0
    revoke: lease.Revoke | None = None  # takes back the engine key made for it
    # whoever started the session approves with it; told once, to them, and kept out of the summary, the log and the
    # agent's own process
    secret: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "harness": self.spec.harness,
            "project": str(self.spec.project),
            "model": self.spec.model,
            "state": self.state,
            "created": self.created,
            "events": len(self.log),
            "pending": list(self.pending.values()),
            "auto_approve_edits": self.spec.auto_approve_edits,
            "mode": self.spec.mode,
            "error": self.error,
        }

    def emit(self, ev: dict[str, Any]) -> None:
        if len(self.log) >= MAX_EVENTS:
            self._forget(MAX_EVENTS // 10)
        ev = {
            **ev,
            "seq": (self.log[-1]["seq"] + 1) if self.log else 1,
            "ts": time.time(),
        }
        self.log.append(ev)
        self.log_bytes += _size(ev)
        while self.log_bytes > MAX_LOG_BYTES and len(self.log) > 1:
            self._forget(1)
        kind = ev["type"]
        if kind == events.STATUS:
            self.state = ev["state"]
        elif kind == events.APPROVAL:
            self.pending[ev["id"]] = ev
        elif kind == events.APPROVAL_DONE:
            self.pending.pop(ev.get("id", ""), None)
        elif kind == events.ERROR:
            self.error = ev.get("message")
        for q in list(self.subscribers):
            if q.qsize() < MAX_QUEUED - 1:
                q.put_nowait(ev)
            else:
                self.end(q)

    def _forget(self, count: int) -> None:
        self.log_bytes -= sum(map(_size, self.log[:count]))
        del self.log[:count]

    def end(self, q: asyncio.Queue[dict[str, Any] | None]) -> None:
        """Drop a watcher: what it has not read is discarded (the log keeps it) and its stream ends."""
        self.subscribers.pop(q, None)
        while not q.empty():
            q.get_nowait()
        q.put_nowait(None)

    def subscribe(
        self, after: int = 0
    ) -> tuple[list[dict[str, Any]], asyncio.Queue[dict[str, Any] | None]]:
        """The log after ``after`` and a queue of the live events that follow it (``None`` ends the stream).

        Replay and subscription happen in one step (no await in between), so no event is lost or repeated."""
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        while len(self.subscribers) >= MAX_SUBSCRIBERS:
            self.end(next(iter(self.subscribers)))
        self.subscribers[q] = None
        return [ev for ev in self.log if ev["seq"] > after], q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any] | None]) -> None:
        self.subscribers.pop(q, None)


class AgentManager:
    def __init__(self, adapters: dict[str, Adapter]) -> None:
        from .harness import search_path

        search_path()
        self.adapters = adapters
        self.sessions: dict[str, Session] = {}

    def detect(self) -> list[Detection]:
        return [a.detect() for a in self.adapters.values()]

    async def create(
        self,
        spec_args: dict[str, Any],
        lend: Callable[[str], Awaitable[tuple[str, lease.Revoke | None]]] | None = None,
    ) -> Session:
        """``lend(session id)`` gives the engine credential the agent is to hold."""
        name = str(spec_args["harness"])
        adapter = self.adapters.get(name)
        if adapter is None:
            raise HarnessError(f"Unknown harness {name!r}.")
        _check_mode(adapter, str(spec_args.get("mode") or "build"))
        for s in list(self.sessions.values()):
            if s.state == "error":
                await self._finish(s)
        # a cancelled session keeps its process (it takes the next message), so it keeps its slot
        live = [s for s in self.sessions.values() if s.state != "closed"]
        closed = [s.id for s in self.sessions.values() if s.state == "closed"]
        for sid in closed[:-MAX_SESSIONS]:
            del self.sessions[sid]
        if len(live) >= MAX_SESSIONS:
            raise HarnessError(
                f"At most {MAX_SESSIONS} agent sessions run at once; close one first."
            )
        sid = uuid.uuid4().hex[:12]
        project = resolve_project(str(spec_args["project"]))
        spec = SessionSpec(**{**spec_args, "project": project, "session": sid})
        session = Session(id=sid, spec=spec)
        ending: set[asyncio.Task[None]] = set()

        def emit(ev: dict[str, Any]) -> None:
            session.emit(ev)
            if ev["type"] == events.STATUS and ev["state"] == "error":
                # no further message is taken: the agent and its files need not wait for the session to be closed
                task = asyncio.create_task(self._discard(session))
                ending.add(task)
                task.add_done_callback(ending.discard)

        self.sessions[session.id] = session
        session.emit(events.status("starting"))
        try:
            if lend is not None:
                spec.api_key, session.revoke = await lend(sid)
            session.process = adapter.create(spec, emit)
            await session.process.start()
            if session.id not in self.sessions or session.state == "closed":
                raise HarnessError(
                    "The session was closed while the agent was starting."
                )
            if proc := getattr(session.process, "proc", None):
                await asyncio.to_thread(orphans.record, proc.pid)
                # a harness that dies by itself must not leave its children until the session is closed
                session.group_watch = process_group.watch(proc)
        except asyncio.CancelledError:
            await self._finish(session)
            raise
        except Exception as e:
            session.emit(events.error(str(e)))
            session.emit(events.status("error"))
            await self._finish(session)
            raise HarnessError(str(e)) from e
        session.emit(events.status("idle"))
        return session

    def get(self, sid: str) -> Session | None:
        return self.sessions.get(sid)

    async def send(
        self,
        session: Session,
        text: str,
        mode: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
    ) -> None:
        if session.process is None or session.state in ("closed", "error"):
            raise HarnessError("This session is not running.")
        if session.state in ("starting", "running", "waiting_approval"):
            raise HarnessError("The agent is still working on the last message.")
        change = mode is not None and mode != session.spec.mode
        if change:
            _check_mode(self.adapters[session.spec.harness], str(mode))
        # taken before the first await, so a second message cannot slip in while the mode changes
        session.emit(events.status("running"))
        try:
            if change:
                await session.process.set_mode(str(mode))
            blocks, how = (
                session.process.attach(attachments) if attachments else ([], [])
            )
            session.emit(
                events.event(
                    "user", text=text, mode=session.spec.mode, attachments=how or None
                )
            )
            await (
                session.process.send(text, blocks)
                if blocks
                else session.process.send(text)
            )
        except Exception as e:
            session.emit(events.error(str(e)))
            session.emit(events.status("idle"))
            raise

    async def answer(self, session: Session, approval_id: str, decision: str) -> None:
        if decision not in events.DECISIONS:
            raise HarnessError(
                f"decision must be one of {', '.join(events.DECISIONS)}."
            )
        if approval_id not in session.pending:
            raise HarnessError(
                "That approval is not pending (answered on another device, or expired)."
            )
        assert session.process is not None
        if decision == "always" and session.pending[approval_id].get("kind") == "shell":
            # Shell commands always ask: "always" for one is answered as "once".
            decision = "once"
        await session.process.answer(approval_id, decision)

    async def cancel(self, session: Session) -> None:
        if session.state in ("closed", "error"):
            return  # there is nothing to stop, and it must not count as usable again
        if session.process is not None:
            await session.process.cancel()
        for aid in list(session.pending):
            session.emit(events.event(events.APPROVAL_DONE, id=aid, decision="reject"))
        session.emit(events.status("cancelled"))

    async def close(self, session: Session) -> None:
        await self._finish(session)
        self.sessions.pop(session.id, None)

    async def _discard(self, session: Session) -> None:
        """End the session's agent and remove its folder."""
        if session.process is not None:
            with contextlib.suppress(Exception):
                await session.process.close()
            if proc := getattr(session.process, "proc", None):
                await asyncio.to_thread(orphans.forget, proc.pid)
        if revoke := session.revoke:
            session.revoke = None
            await revoke()
        await asyncio.to_thread(
            shutil.rmtree, session.spec.private_home, ignore_errors=True
        )

    async def _finish(self, session: Session) -> None:
        await self._discard(session)
        session.emit(events.status("closed"))
        for q in list(session.subscribers):
            q.put_nowait(None)

    async def shutdown(self) -> None:
        await asyncio.gather(
            *(self._finish(s) for s in list(self.sessions.values())),
            return_exceptions=True,
        )
        self.sessions.clear()
