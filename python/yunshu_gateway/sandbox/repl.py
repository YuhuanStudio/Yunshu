"""A persistent Python process per container (a REPL), run under srt with the same limits as a bash call.

State (variables, imports, open files) lives in the process between calls. A call is bounded in wall
time (``YUNSHU_CODE_EXECUTION_TIMEOUT``, counted only while code runs, not while it waits for the
client's answer to a tool call) and in memory (resident size of the whole tree, sampled every 100
ms); when a limit is hit the whole process group is killed and the next call starts a clean process
(the state is gone, which the result says). A cell that writes more than 1 MiB kills the process too.

A cell may await tools the request declared (programmatic tool calling): the call is returned to the
caller as ``ReplOutcome(status="tool_calls")``, the process waits, and :meth:`ReplSession.resume`
hands it the results. A session nobody resumes within ``PAUSE_TTL`` seconds is killed.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import files as cfiles
from .containers import MAX_CONTAINER_BYTES
from .supervisor import DISK_SAMPLE_S, _tree_rss, dir_bytes, kill_tree, with_rlimits

logger = logging.getLogger("yunshu.sandbox")

PAUSE_TTL = 270.0  # seconds a paused cell waits for the client's tool results
IDLE_TTL = 600.0  # seconds an unused REPL process may stay alive
REAP_SECONDS = 60.0  # how often idle ones are looked for
MAX_SESSIONS = (
    4  # live REPL processes (each holds memory); the least recently used is closed
)
START_TIMEOUT = 30.0
MAX_TOOL_CALLS = 256  # tool calls one cell may make (a loop of round trips ends here)
MAX_CALL_BYTES = 1024 * 1024  # size of one call's arguments
GRACE = 0.05  # collect tool calls issued in the same event-loop turn (asyncio.gather)
WORKER_FILE = "repl_worker.py"


class ReplError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code  # "no_pending" | "busy" | "unavailable"
        self.message = message


@dataclass
class ReplOutcome:
    status: str  # done | tool_calls | timeout | oom | disk | overflow | too_many_calls | crashed
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0
    calls: list[dict] = field(default_factory=list)  # {"call_id", "name", "input"}
    state_lost: bool = False  # the process was killed or replaced: variables are gone
    elapsed: float = 0.0


def worker_source() -> str:
    return (Path(__file__).parent / WORKER_FILE).read_text()


class ReplSession:
    """One container's Python process. All methods run on the gateway's event loop."""

    def __init__(self, executor, container):
        self.ex = executor
        self.c = container
        self.proc: asyncio.subprocess.Process | None = None
        self.queue: asyncio.Queue[dict] | None = None
        self._lock = asyncio.Lock()
        self._tasks: list[asyncio.Task] = []
        self._pause_timer: asyncio.Task | None = None
        self.pending: dict[str, dict] = {}  # call_id -> call, while paused
        self._budget = 0.0  # wall-clock seconds this cell may still run
        self._mem = 0
        self._lost = False  # a previous process died
        self.last_used = time.monotonic()
        self.stderr_tail = b""
        self.meta: dict = {}  # the caller's bookkeeping for a paused cell (e.g. the server tool id)
        self._active = (
            False  # a call is being driven (its watcher-reported memory kill is read)
        )
        self._allowed: set[str] = set()  # tool names the current cell may call
        self._calls_made = 0

    # ── process ──────────────────────────────────────────────────────────────
    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    @property
    def paused(self) -> bool:
        return bool(self.pending)

    async def _spawn(self) -> None:
        c = self.c
        # new at every start: user code may have edited it, or put a link in its place
        await asyncio.to_thread(
            cfiles.replace_own_file, c, WORKER_FILE, worker_source().encode()
        )
        out_path, err_path = c.tmp / ".repl.out", c.tmp / ".repl.err"
        argv = self.ex.srt_argv(
            c,
            [
                "/usr/bin/env",
                f"TMPDIR={c.tmp}/",
                f"TMPPREFIX={c.tmp / 'zsh'}",
                "python3",
                "-u",
                str(c.path / WORKER_FILE),
                str(out_path),
                str(err_path),
            ],
        )
        out_dir = cfiles.make_output_dir(c, "repl", exist_ok=True)
        self.proc = await asyncio.create_subprocess_exec(
            *with_rlimits(argv, 3600, 256 * 1024 * 1024, 1024),
            env=self.ex.env(c, out_dir),
            cwd=str(c.work),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=32 * 1024 * 1024,
            start_new_session=True,
        )
        self.queue = asyncio.Queue()
        self.stderr_tail = b""
        self._tasks = [
            asyncio.create_task(self._pump_stdout(self.proc, self.queue)),
            asyncio.create_task(self._pump_stderr(self.proc)),
            asyncio.create_task(self._watch_memory(self.proc.pid, self.queue)),
        ]
        try:
            msg = await asyncio.wait_for(self.queue.get(), START_TIMEOUT)
        except TimeoutError:
            self.kill()
            raise ReplError("unavailable", "the Python process did not start") from None
        if msg.get("op") != "ready":
            tail = self.stderr_tail.decode("utf-8", "replace")[-300:]
            self.kill()
            raise ReplError(
                "unavailable", f"the Python process failed to start: {tail}"
            )

    async def _pump_stdout(self, proc, q: asyncio.Queue) -> None:
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                with contextlib.suppress(ValueError):
                    m = json.loads(line)
                    if isinstance(m, dict):
                        q.put_nowait(m)
        except (asyncio.CancelledError, ValueError, asyncio.LimitOverrunError):
            pass
        q.put_nowait({"op": "eof"})

    async def _pump_stderr(self, proc) -> None:
        try:
            while True:
                b = await proc.stderr.read(4096)
                if not b:
                    return
                self.stderr_tail = (self.stderr_tail + b)[-4096:]
        except asyncio.CancelledError:
            pass

    def kill(self) -> None:
        """Kill the process group now (sync: also called from a container delete)."""
        if self._pause_timer:
            self._pause_timer.cancel()
            self._pause_timer = None
        proc, self.proc = self.proc, None
        if proc is not None:
            if proc.returncode is None:
                kill_tree(proc.pid)
            self._lost = True
            with contextlib.suppress(RuntimeError):  # no loop at interpreter exit
                self._reap = asyncio.get_running_loop().create_task(proc.wait())
        for t in self._tasks:
            t.cancel()
        self._tasks = []
        self.pending = {}

    async def close(self) -> None:
        self.kill()
        reap = getattr(self, "_reap", None)
        if reap is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(reap, 5)

    # ── cells ────────────────────────────────────────────────────────────────
    def _send(self, obj: dict) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())

    async def run(
        self,
        code: str,
        tools: list[dict] | None,
        *,
        timeout: float,
        mem_bytes: int,
        meta: dict | None = None,
        fresh: bool = False,
    ) -> ReplOutcome:
        """Run a cell. Cancels a cell that is still waiting for tool results (its state is lost).
        ``fresh`` starts a clean process first, after any cell still running has finished: a stateless call
        beside another one in the same turn must not kill the process the other is driving."""
        self.last_used = time.monotonic()
        if self.paused:
            self.kill()
        async with self._lock:
            if fresh:
                await self.close()
                self._lost = False
            self._mem = mem_bytes  # before a spawn: the process-long watcher reads it
            lost = False
            if not self.alive:
                lost = self._lost or self.proc is not None
                self._lost = False
                await self._spawn()
            self._budget = float(timeout)
            self._mem = mem_bytes
            self._allowed = {t["name"] for t in tools or []}
            self._calls_made = 0
            self.meta = dict(meta or {})
            self._send(
                {
                    "op": "exec",
                    "id": os.urandom(6).hex(),
                    "code": code,
                    "tools": tools or [],
                }
            )
            out = await self._drive()
            out.state_lost = out.state_lost or lost
            return out

    async def resume(self, results: dict[str, tuple[object, bool]]) -> ReplOutcome:
        """Hand the client's tool results to a paused cell; ``{call_id: (content, is_error)}``."""
        if not self.paused or set(results) != set(self.pending):
            raise ReplError(
                "no_pending",
                "These tool results do not match the code execution that is waiting.",
            )
        if self._pause_timer:
            self._pause_timer.cancel()
            self._pause_timer = None
        self.last_used = time.monotonic()
        async with self._lock:
            # The check above ran before the lock: a concurrent resume with the same ids may have finished since.
            if not self.paused or set(results) != set(self.pending):
                raise ReplError(
                    "no_pending",
                    "These tool results do not match the code execution that is waiting.",
                )
            ids = list(self.pending)
            self.pending = {}
            for cid in ids:
                content, is_err = results[cid]
                self._send(
                    {
                        "op": "tool_result",
                        "call_id": cid,
                        "content": content,
                        "is_error": is_err,
                    }
                )
            return await self._drive()

    async def _watch_memory(self, pid: int, q: asyncio.Queue) -> None:
        """Lives as long as the process: a cell's threads can keep allocating after it returned."""
        last_disk = time.monotonic()
        while True:
            await asyncio.sleep(0.1)
            if self.proc is None or self.proc.pid != pid:
                return
            if time.monotonic() - last_disk >= DISK_SAMPLE_S:
                last_disk = time.monotonic()
                if (
                    await asyncio.to_thread(dir_bytes, self.c.path)
                    > MAX_CONTAINER_BYTES
                ):
                    if self._active:
                        kill_tree(pid)
                        q.put_nowait({"op": "disk"})
                    else:
                        logger.info(
                            "code_exec container=%s idle process over disk quota",
                            self.c.id,
                        )
                        self.kill()
                    return
            if _tree_rss(pid) > self._mem:
                if self._active:
                    kill_tree(pid)
                    q.put_nowait({"op": "oom"})  # the running call reports it
                else:
                    logger.info(
                        "code_exec container=%s idle process over memory", self.c.id
                    )
                    self.kill()
                return

    async def _drive(self) -> ReplOutcome:
        assert self.proc is not None and self.queue is not None
        q = self.queue
        t0 = time.monotonic()
        calls: list[dict] = []
        self._active = True

        def spent() -> float:
            return time.monotonic() - t0

        def fail(status: str) -> ReplOutcome:
            self.kill()
            return ReplOutcome(status, elapsed=spent(), state_lost=True)

        try:
            while True:
                left = self._budget - spent()
                try:
                    msg = await asyncio.wait_for(q.get(), max(left, 0.0))
                except TimeoutError:
                    return fail("timeout")
                op = msg.get("op")
                if op == "tool_call":
                    # the process is untrusted: only declared tools, bounded count and size
                    if str(msg.get("name")) not in self._allowed or not isinstance(
                        msg.get("call_id"), str
                    ):
                        continue
                    if (
                        len(json.dumps(msg.get("input")).encode()) > MAX_CALL_BYTES
                        or self._calls_made >= MAX_TOOL_CALLS
                    ):
                        return fail("too_many_calls")
                    self._calls_made += 1
                    calls.append(msg)
                    deadline = time.monotonic() + GRACE
                    while True:  # tool calls issued together (asyncio.gather)
                        wait = deadline - time.monotonic()
                        if wait <= 0:
                            break
                        try:
                            m2 = await asyncio.wait_for(q.get(), wait)
                        except TimeoutError:
                            break
                        if m2.get("op") == "tool_call":
                            if str(
                                m2.get("name")
                            ) not in self._allowed or not isinstance(
                                m2.get("call_id"), str
                            ):
                                continue
                            if (
                                self._calls_made >= MAX_TOOL_CALLS
                                or len(json.dumps(m2.get("input")).encode())
                                > MAX_CALL_BYTES
                            ):
                                return fail("too_many_calls")
                            self._calls_made += 1
                            calls.append(m2)
                        else:
                            q.put_nowait(m2)
                            break
                    self._budget = max(0.0, self._budget - spent())
                    self.pending = {
                        str(m["call_id"]): {
                            "call_id": str(m["call_id"]),
                            "name": str(m.get("name") or ""),
                            "input": m.get("input")
                            if isinstance(m.get("input"), dict)
                            else {},
                        }
                        for m in calls
                    }
                    self._pause_timer = asyncio.create_task(self._expire_pause())
                    return ReplOutcome(
                        "tool_calls", calls=list(self.pending.values()), elapsed=spent()
                    )
                if op == "done":
                    return ReplOutcome(
                        "done",
                        stdout=str(msg.get("stdout") or ""),
                        stderr=str(msg.get("stderr") or ""),
                        return_code=int(msg.get("return_code") or 0),
                        elapsed=spent(),
                    )
                if op == "oom":
                    return fail("oom")
                if op == "disk":
                    return fail("disk")
                if op == "overflow":
                    return fail("overflow")
                if op == "eof":
                    tail = self.stderr_tail.decode("utf-8", "replace")
                    out = fail("crashed")
                    out.stderr = tail[-2000:]
                    return out
        except asyncio.CancelledError:
            # the request went away mid-cell: its "done" would answer the NEXT call, so the process
            # (and its state) goes with it
            self.kill()
            raise
        finally:
            self._active = False

    async def _expire_pause(self) -> None:
        try:
            await asyncio.sleep(PAUSE_TTL)
        except asyncio.CancelledError:
            return
        if self.paused:
            logger.info("code_exec container=%s paused cell expired", self.c.id)
            self.kill()


def _cell_busy(s: ReplSession) -> bool:
    """A cell is being driven, or it is paused waiting for the client's tool results."""
    return s.paused or s._active


class ReplPool:
    def __init__(self) -> None:
        self.sessions: dict[str, ReplSession] = {}
        self._reaper: asyncio.Task | None = None
        self._closed: set[str] = set()  # containers whose process this pool closed

    def busy(self, cid: str) -> bool:
        """A cell of this container is being driven, or it waits for the client's tool results.
        Container GC reads this before it deletes a container out from under a running command."""
        s = self.sessions.get(cid)
        return s is not None and _cell_busy(s)

    def reap(self, keep: str = "") -> None:
        """Close the processes nobody used for ``IDLE_TTL``; a running or paused cell stays."""
        now = time.monotonic()
        for cid, s in list(self.sessions.items()):
            if cid != keep and not _cell_busy(s) and now - s.last_used > IDLE_TTL:
                self.drop(cid)

    async def _reap_loop(self) -> None:
        while self.sessions:
            await asyncio.sleep(REAP_SECONDS)
            self.reap()

    def get(self, executor, container) -> ReplSession:
        now = time.monotonic()
        self.reap(keep=container.id)
        found = self.sessions.get(container.id)
        if found is None:
            while len(self.sessions) >= MAX_SESSIONS:
                idle = sorted(
                    self.sessions.items(),
                    key=lambda kv: (
                        kv[1]._active,
                        kv[1].paused,
                        kv[1].last_used,
                    ),  # a running cell goes last
                )
                self.drop(idle[0][0])
            found = ReplSession(executor, container)
            if (
                container.id in self._closed
            ):  # the next cell says the variables are gone
                self._closed.discard(container.id)
                found._lost = True
            self.sessions[container.id] = found
        else:
            found.c = container
        found.last_used = now
        with contextlib.suppress(RuntimeError):  # no loop: reaped on the next call
            loop = asyncio.get_running_loop()
            if self._reaper is None or self._reaper.done():
                self._reaper = loop.create_task(self._reap_loop())
        return found

    def find_pending(self, tool_use_ids: set[str]) -> ReplSession | None:
        """The paused cell whose programmatic tool calls carry these tool_use ids."""
        for s in self.sessions.values():
            calls = (s.meta.get("ptc") or {}).get("calls") or {}
            if s.paused and calls and set(calls) <= set(tool_use_ids):
                return s
        return None

    def peek(self, cid: str) -> ReplSession | None:
        return self.sessions.get(cid)

    def drop(self, cid: str) -> None:
        s = self.sessions.pop(cid, None)
        if s is not None:
            s.kill()
            self._closed.add(cid)

    def forget(self, cid: str) -> None:
        """The container was deleted: close its process, and nothing is left to tell."""
        self.drop(cid)
        self._closed.discard(cid)

    def drop_all(self) -> None:
        for cid in list(self.sessions):
            self.drop(cid)


_pool: ReplPool | None = None


def get_pool() -> ReplPool:
    """The process-wide pool, created on first use; creating it hooks container deletion and exit."""
    global _pool
    if _pool is None:
        from .containers import on_delete

        _pool = ReplPool()
        on_delete(_pool.forget)
        atexit.register(_pool.drop_all)
    return _pool
