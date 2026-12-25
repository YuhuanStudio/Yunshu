"""Leases of jobs outside the server: what each may use of the machine's memory, and when it may use the GPU.

A job names its process and the bytes it needs, and waits for a grant before it allocates. The server then owns the
stopping: it measures the job's whole process tree, stops it (SIGSTOP) while an interactive request is served, and ends
it when such a request needs its memory. Stopping gives back GPU time only, never memory, so a stopped job keeps
its full grant.

``ExternalJobs.tick`` is the one place where time passes: the caller hands it what the host looks like now. Nothing here
imports MLX or reads the server's own state.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
import uuid
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

QUEUED, GRANTED, REVOKING, ENDED = "queued", "granted", "revoking", "ended"
# reading a process's swapped bytes runs a tool (about 30 ms): only where it can matter
SWAP_PROBE_MIN_BYTES = 1 << 30
# a job that holds less is not worth ending for its memory
REVOKE_MIN_BYTES = 256 << 20
# a job this far over its declaration is the first to go when the Mac runs out of memory: a share of it, at least 1 GiB, and
# for a job that declared next to nothing what such a job takes without harm
OVERRUN, OVERRUN_MIN_BYTES, UNDECLARED_BYTES = 0.15, 1 << 30, 4 << 30
# a Mac short of memory this long ends a job also when none has gone over its declaration (another program took it)
SHORT_S = 10.0


# ── processes ───────────────────────────────────────────────────────────


class _Rusage(ctypes.Structure):  # rusage_info_v0
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("values", ctypes.c_uint64 * 10)]


_FOOTPRINT, _STARTED = 7, 8


class _Short(ctypes.Structure):  # proc_bsdshortinfo
    _fields_ = [
        *((n, ctypes.c_uint32) for n in ("pid", "ppid", "pgid", "status")),
        ("comm", ctypes.c_char * 16),
        *((n, ctypes.c_uint32) for n in ("flags", "uid", "gid", "ruid", "rgid")),
        *((n, ctypes.c_uint32) for n in ("svuid", "svgid", "rfu")),
    ]


_ALL_PIDS, _SHORT_INFO = 1, 13


@dataclass(frozen=True)
class Row:
    ppid: int
    pgid: int
    uid: int


class Processes:
    """What the operating system says about processes; tests replace it only to fake a reused pid or swap."""

    def __init__(self) -> None:
        self._lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)

    def table(self) -> dict[int, Row]:
        """Every process that lives. Asked of the system directly: starting ``ps`` forks this process, and a fork of a server
        with 40 GB mapped costs the chat that is being served."""
        for _ in range(3):
            room = self._lib.proc_listpids(_ALL_PIDS, 0, None, 0) // 4 + 256
            pids = (ctypes.c_int32 * room)()
            n = self._lib.proc_listpids(_ALL_PIDS, 0, pids, ctypes.sizeof(pids)) // 4
            if 0 < n < room:
                break
        else:
            raise OSError(ctypes.get_errno(), "the processes cannot be listed")
        out, info = {}, _Short()
        size, ref, ask = ctypes.sizeof(info), ctypes.byref(info), self._lib.proc_pidinfo
        for pid in pids[:n]:
            if pid > 0 and ask(pid, _SHORT_INFO, ctypes.c_uint64(0), ref, size) == size:
                out[pid] = Row(info.ppid, info.pgid, info.uid)
        return out

    def _usage(self, pid: int) -> _Rusage | None:
        usage = _Rusage()
        failed = self._lib.proc_pid_rusage(pid, 0, ctypes.byref(usage))
        return None if failed else usage

    def started(self, pid: int) -> int | None:
        """The process's start time: with the pid it names one process for good. None when it is gone."""
        usage = self._usage(pid)
        return None if usage is None else int(usage.values[_STARTED])

    def footprint(self, pid: int) -> int:
        """Physical footprint, Metal buffers and swapped or compressed pages included."""
        usage = self._usage(pid)
        return 0 if usage is None else int(usage.values[_FOOTPRINT])

    def swapped(self, pid: int) -> int:
        """The part of the footprint that is swapped or compressed: the process will pull it back."""
        try:
            out = subprocess.run(
                ["/usr/bin/footprint", "--swapped", "-f", "bytes", "-p", str(pid)],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
                close_fds=False,  # with the full path: spawned, not forked (``table``)
            ).stdout
            m = re.search(r"^\s*\d+ B\s+(\d+) B\s.*\sTOTAL\s*$", out, re.MULTILINE)
            return int(m[1]) if m else 0
        except (OSError, subprocess.SubprocessError):
            logger.debug("swapped bytes of %d unreadable", pid, exc_info=True)
            return 0

    def signal(self, pid: int, sig: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, sig)

    def signal_group(self, pgid: int, sig: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)


# ── leases ──────────────────────────────────────────────────────────────


@dataclass
class Lease:
    id: str
    label: str
    bytes: int  # declared
    gpu: bool
    quiet: bool
    members: dict[int, int]  # pid -> start time, every process of the job seen alive
    asked_at: float  # wall clock
    state: str = QUEUED
    reason: str = "waiting"
    grant: int = (
        0  # what it may reach: the declaration, or more once it was seen using more
    )
    used: int = 0  # resident bytes of the tree (footprint without what is swapped out)
    size: int = 0  # footprint now, with what is swapped out
    peak: int = 0  # largest footprint
    stopped: bool = False
    held: bool = False  # its client wants it stopped (another job of the client runs)
    waits: bool = (
        False  # its process stopped itself before it asked: the grant continues it
    )
    stopped_at: float | None = None  # wall clock
    contended_at: float | None = None  # a quiet lease met a request
    granted_at: float | None = None
    revoked_at: float | None = None
    revoked_for: str | None = (
        None  # why the server ended it; ``reason`` says only that it did once it is gone
    )

    @property
    def promise(self) -> int:
        """Bytes it may still take from the host: its unused grant, and what it has in swap."""
        if self.state not in (GRANTED, REVOKING):
            return 0
        return max(0, self.grant - self.used)

    @property
    def excess(self) -> int:
        """Bytes it holds now beyond what an honest declaration may miss; 0 for a job within it."""
        slack = max(OVERRUN_MIN_BYTES, int(self.bytes * OVERRUN))
        return max(
            0,
            self.size
            - max(
                self.bytes + slack,
                UNDECLARED_BYTES if self.bytes < OVERRUN_MIN_BYTES // 4 else 0,
            ),
        )

    def waits_since(self) -> float | None:
        """Since when (wall clock) the job makes no progress for others' sake; None: it runs or has ended."""
        if self.state == QUEUED:
            return self.asked_at
        return self.stopped_at if self.stopped else None

    def key(self) -> tuple:
        """What a waiting client reacts to."""
        return self.state, self.reason, self.stopped, self.contended_at

    def mark(self) -> str:
        """Names the state a client has seen, for its next long poll; the same after a restart of the server."""
        return f"{zlib.crc32(repr(self.key()).encode()):08x}"

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "mark": self.mark(),
            "label": self.label,
            "state": self.state,
            "reason": self.reason,
            "bytes": self.bytes,
            "grant_bytes": self.grant,
            "used_bytes": self.used,
            "peak_bytes": self.peak,
            "gpu": self.gpu,
            "quiet": self.quiet,
            "stopped": self.stopped,
            "contended_at": self.contended_at,
            "asked_at": self.asked_at,
            "granted_at": self.granted_at,
            "revoked_for": self.revoked_for,
        }


@dataclass(frozen=True)
class Host:
    """The host as one ``tick`` sees it."""

    # bytes a background job may take now: every promise, the reserve and the standing reserve taken off. Asked right before
    # a grant: the look at the processes takes seconds on a swapping Mac, and a request may be admitted meanwhile
    room: Callable[[], int]
    interactive: bool  # an interactive request is being served
    any_request: bool = False  # a request of any class is being served
    # how much of what is kept free for macOS is really free now, no promise counted: 1.0 all of it (or more), 0.5 half
    reserve_left: Callable[[], float] = lambda: 1.0


@dataclass(frozen=True)
class _Seen:
    """What one look at a job's processes found."""

    members: dict[int, int]
    footprint: int
    swapped: int


@dataclass(frozen=True)
class _Facts:
    """What request threads and the event loop ask, as plain values: they never wait for a look at the processes."""

    promised: int = 0
    active: bool = False
    holding: bool = False
    growing: bool = False


@dataclass
class _Clock:
    interactive_at: float = float("-inf")
    request_at: float = float("-inf")


@dataclass
class ExternalJobs:
    path: Path | None = (
        None  # the lease file: a restarted server finds its running jobs in it
    )
    processes: Processes = field(default_factory=Processes)
    clock: Callable[[], float] = time.monotonic
    resume_s: float = (
        30.0  # a stopped job goes on after this long without an interactive request
    )
    regrant_s: float = 60.0  # after a revoke, and for a quiet lease: this long without one before a grant
    grace_s: float = 10.0  # from SIGTERM to SIGKILL
    keep_ended: int = 64

    def __post_init__(self) -> None:
        self._lock = threading.RLock()
        self._leases: dict[str, Lease] = {}
        self._seen = _Clock()
        self._interactive = False
        self._term_at: dict[str, float] = {}
        self._came_back = False  # a job was revoked: the user is at work, so grants wait ``regrant_s``
        self._short_since: float | None = None
        self._growing: set[str] = set()
        self.version = 0  # grows with every change a waiting client may care about
        self._facts = _Facts()
        self._load()
        if self._leases:
            # before the server loads its model: a job that already uses its grant would count twice
            try:
                self._take(self._look())
            except (OSError, subprocess.SubprocessError):
                logger.warning(
                    "jobs of the last server not measured yet", exc_info=True
                )
        self._publish()

    # -- the client's calls ----------------------------------------------------------------------------

    def ask(
        self,
        label: str,
        nbytes: int,
        pid: int,
        *,
        gpu: bool,
        quiet: bool = False,
        waits: bool = False,
    ) -> Lease:
        """A queued lease for the process tree of ``pid``. ValueError for a process the server must not signal."""
        if nbytes < 0:
            raise ValueError("bytes must not be negative")
        table = self.processes.table()
        self._refuse_foreign(pid, table)
        started = self.processes.started(pid)
        if started is None:
            raise ValueError(f"process {pid} is not running")
        lease = Lease(
            id="lease_" + uuid.uuid4().hex[:12],
            label=label[:80],
            bytes=int(nbytes),
            gpu=gpu or quiet,
            quiet=quiet,
            waits=waits,
            members={pid: started},
            asked_at=time.time(),
        )
        tree = self._tree(lease.members, table)
        with self._lock:
            # a child with its own lease would be counted in both
            if any(
                pid in self._tree(x.members, table) or tree.keys() & x.members.keys()
                for x in self._active()
            ):
                raise ValueError(f"process {pid} already belongs to a lease")
            self._leases[lease.id] = lease
            self._changed()
        return lease

    def _refuse_foreign(self, pid: int, table: dict[int, Row]) -> None:
        row = table.get(pid)
        if row is None:
            raise ValueError(f"process {pid} is not running")
        if row.uid != os.getuid():
            raise ValueError(f"process {pid} belongs to another user")
        above, up = set(), os.getpid()
        while up > 0 and up not in above:
            above.add(up)
            up = table[up].ppid if up in table else 0
        if pid <= 1 or pid in above:
            raise ValueError(f"process {pid} is the server or one of its parents")

    def release(self, lease_id: str) -> bool:
        """The client is done with it. A stopped job is continued first: nothing may stay stopped without an owner."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.state == ENDED:
                return False
            if lease.state == REVOKING:
                return True  # still being ended: its memory counts until it is gone
            self._continue(lease)
            self._end(lease, "released")
            return True

    def hold(self, lease_id: str, on: bool) -> bool:
        """The client stops its job, or lets it go on. One owner sends every signal, so the two reasons to stop a job
        (a request, the client's own order of work) cannot undo each other."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.state != GRANTED:
                return False
            lease.held = on
            if on:
                self._stop(lease)
            elif self._may_run(lease, self.clock()):
                self._continue(lease)
            self._changed()
            return True

    def get(self, lease_id: str) -> Lease | None:
        return self._leases.get(lease_id)

    def leases(self) -> list[Lease]:
        # one step for the interpreter, so without the lock: the event loop asks, and a signal holds the lock while ``ps`` runs
        return list(self._leases.values())

    def _active(self) -> list[Lease]:
        return [x for x in self._leases.values() if x.state != ENDED]

    def active(self) -> bool:
        return self._facts.active

    def holding(self) -> bool:
        """A job holds memory it was granted, or is being ended for it."""
        return self._facts.holding

    def growing(self) -> bool:
        """A job took more memory since the last look: the next look comes sooner."""
        return self._facts.growing

    def revoking(self) -> bool:
        with self._lock:
            return any(x.state == REVOKING for x in self._active())

    # -- the ledger's questions --------------------------------------------------------------------------

    def promised_bytes(self) -> int:
        return self._facts.promised

    def _publish(self) -> None:
        active = self._active()
        self._facts = _Facts(
            promised=sum(x.promise for x in active),
            active=bool(active),
            holding=any(x.state in (GRANTED, REVOKING) for x in active),
            growing=any(x.state == GRANTED and x.id in self._growing for x in active),
        )

    def revoke_newest(self, reason: str) -> Lease | None:
        """End the newest granted job for its memory; None when there is none that holds enough to help. Its memory is
        back when it is ``ended``."""
        with self._lock:
            granted = [
                x
                for x in self._active()
                if x.state == GRANTED and max(x.grant, x.used) >= REVOKE_MIN_BYTES
            ]
            if not granted:
                return None
            lease = max(granted, key=lambda x: x.granted_at or 0.0)
            self._came_back = True
            self._revoke(lease, reason)
            return lease

    def _revoke(self, lease: Lease, reason: str) -> None:
        lease.state, lease.reason, lease.revoked_for = REVOKING, reason, reason
        lease.revoked_at = time.time()
        self._term_at[lease.id] = self.clock()
        self._signal(lease, signal.SIGTERM)
        # a stopped process sees SIGTERM only once it is continued
        self._signal(lease, signal.SIGCONT)
        lease.stopped = False
        logger.info("Lease %s (%s) revoked: %s", lease.id, lease.label, reason)
        self._changed()

    def _protect_host(self, host: Host, now: float) -> None:
        """The Mac runs out of memory and nobody has asked for anything: work that can wait goes before macOS swaps. Judged by
        what is really free, never by promises. A job far over its declaration goes as soon as it lives on what is kept for
        macOS; any other, the newest first, when half of that is gone for ``SHORT_S`` (a program of the user took it)."""
        holding = [
            x
            for x in self._active()
            if x.state == GRANTED and x.size >= REVOKE_MIN_BYTES
        ]
        left = host.reserve_left() if holding else 1.0
        if left >= 0.5:
            self._short_since = None
        elif self._short_since is None:
            self._short_since = now
        if left >= 1.0 or any(x.state == REVOKING for x in self._active()):
            return
        over = [x for x in holding if x.excess > 0]
        if over:
            lease = max(over, key=lambda x: x.excess)
            why = (
                f"this Mac has no memory left, and the job uses {lease.size / 2**30:.1f} GiB, "
                f"{lease.bytes / 2**30:.1f} declared"
            )
        elif self._short_since is not None and now - self._short_since >= SHORT_S:
            lease = max(holding, key=lambda x: x.granted_at or 0.0)
            why = "this Mac has no memory left"
        else:
            return
        self._short_since = None  # one goes, and the time counts anew
        self._revoke(lease, why)

    # -- time --------------------------------------------------------------------------------------------

    def tick(self, host: Host) -> None:
        """Measure every job, then stop, continue, end and grant as ``host`` demands."""
        self.give_way(host)
        seen = self._look()  # may run ``footprint``: without the lock
        with self._lock:
            now = self.clock()
            self._take(seen)
            self._finish_revokes(now)
            self._share_gpu(host, now)
            self._protect_host(host, now)
            self._grant(host, now)
            self._publish()

    def give_way(self, host: Host) -> None:
        """What a request changes the moment it comes: the jobs on the GPU stop. No job is measured for it."""
        self.note(host.interactive, host.any_request)
        with self._lock:
            self._share_gpu(host, self.clock())
            self._publish()

    def note(self, interactive: bool, any_request: bool) -> None:
        """What is served now. Told also while there is no job: the first one asks how long the server has been quiet."""
        now = self.clock()
        self._interactive = interactive
        if interactive:
            self._seen.interactive_at = now
        if interactive or any_request:
            self._seen.request_at = now

    def _look(self) -> dict[str, _Seen]:
        with self._lock:
            asked = {x.id: dict(x.members) for x in self._active()}
        table = self.processes.table() if asked else {}
        out = {}
        for lease_id, known in asked.items():
            members = self._tree(known, table)
            footprint = swapped = 0
            for pid in members:
                size = self.processes.footprint(pid)
                footprint += size
                if size >= SWAP_PROBE_MIN_BYTES:
                    swapped += min(size, self.processes.swapped(pid))
            out[lease_id] = _Seen(members, footprint, swapped)
        return out

    def _take(self, seen: dict[str, _Seen]) -> None:
        """What the look found, for the leases that are still there; one asked for meanwhile is measured next time."""
        for lease in self._active():
            if (found := seen.get(lease.id)) is not None:
                self._measured(lease, found)

    def _measured(self, lease: Lease, found: _Seen) -> None:
        if found.members != lease.members:
            lease.members = found.members
            self._save()
        if not lease.members:
            self._end(lease, "revoked" if lease.state == REVOKING else "exited")
            return
        footprint = found.footprint
        if footprint - found.swapped > lease.used + REVOKE_MIN_BYTES:
            self._growing.add(lease.id)
        else:
            self._growing.discard(lease.id)
        lease.used, lease.size = footprint - found.swapped, footprint
        lease.peak = max(lease.peak, footprint)
        if lease.state == GRANTED and footprint > lease.grant:
            if lease.grant == lease.bytes:
                logger.warning(
                    "Lease %s (%s) uses %.1f GiB, declared %.1f",
                    lease.id,
                    lease.label,
                    footprint / 2**30,
                    lease.bytes / 2**30,
                )
            lease.grant = footprint
            self._changed()

    def _tree(self, members: dict[int, int], table: dict[int, Row]) -> dict[int, int]:
        """The job is everything it started: children, and what shares a process group only it uses."""
        alive = {
            pid: start
            for pid, start in members.items()
            if pid in table and self.processes.started(pid) == start
        }
        while True:
            groups = {table[pid].pgid for pid in alive}
            leads = {g for g in groups if g in alive}
            new = [
                pid
                for pid, row in table.items()
                if pid not in alive
                and (row.ppid in alive or row.pgid in leads)
                and pid != os.getpid()
            ]
            found = {
                pid: start
                for pid in new
                if (start := self.processes.started(pid)) is not None
            }
            if not found:
                return alive
            alive |= found

    def _signal(self, lease: Lease, sig: int) -> None:
        """Signal the job's processes: a whole group at once where the group is only the job's (a process it forks
        meanwhile is reached too), else one by one. A pid that now names another process is never signalled."""
        table = self.processes.table()
        lease.members = self._tree(lease.members, table)
        by_group: dict[int, set[int]] = {}
        for pid, row in table.items():
            by_group.setdefault(row.pgid, set()).add(pid)
        for group in {table[pid].pgid for pid in lease.members if pid in table}:
            mine = by_group[group] & set(lease.members)
            if mine == by_group[group] and group > 1:
                self.processes.signal_group(group, sig)
                continue
            for pid in mine:
                if self.processes.started(pid) == lease.members[pid]:
                    self.processes.signal(pid, sig)

    def _finish_revokes(self, now: float) -> None:
        for lease in self._active():
            if (
                lease.state == REVOKING
                and now - self._term_at.get(lease.id, float("-inf")) >= self.grace_s
            ):
                self._signal(lease, signal.SIGKILL)

    def _share_gpu(self, host: Host, now: float) -> None:
        for lease in self._active():
            if lease.state != GRANTED:
                continue
            if lease.quiet and host.any_request and lease.contended_at is None:
                lease.contended_at = time.time()
                self._changed()
            if lease.held or (lease.gpu and host.interactive):
                self._stop(lease)
            elif self._may_run(lease, now):
                self._continue(lease)

    def _may_run(self, lease: Lease, now: float) -> bool:
        return not lease.held and (
            not lease.gpu
            or (
                not self._interactive
                and now - self._seen.interactive_at >= self.resume_s
            )
        )

    def _stop(self, lease: Lease) -> None:
        if not lease.stopped:
            self._signal(lease, signal.SIGSTOP)
            lease.stopped, lease.stopped_at = True, time.time()
            self._changed()

    def _continue(self, lease: Lease) -> None:
        if lease.stopped:
            self._signal(lease, signal.SIGCONT)
            lease.stopped, lease.stopped_at = False, None
            self._changed()

    def _grant(self, host: Host, now: float) -> None:
        """In the order asked; one that does not fit now does not block a smaller one behind it."""
        if not any(x.state == QUEUED for x in self._active()):
            return
        self._publish()  # what the look found is part of the room
        room = host.room()
        if now - self._seen.interactive_at >= self.regrant_s:
            self._came_back = False
        for lease in sorted(self._active(), key=lambda x: x.asked_at):
            if lease.state != QUEUED:
                continue
            why = self._why_not(
                lease.bytes, lease.gpu, lease.quiet, room, host.any_request, now
            )
            if why is not None:
                if why != lease.reason:
                    lease.reason = why
                    self._changed()
                continue
            lease.state, lease.reason = GRANTED, "granted"
            lease.grant = max(lease.bytes, lease.peak)
            lease.granted_at = time.time()
            room -= lease.promise
            if lease.waits:
                self._signal(lease, signal.SIGCONT)
            logger.info(
                "Lease %s (%s) granted: %.1f GiB",
                lease.id,
                lease.label,
                lease.grant / 2**30,
            )
            self._changed()

    def _why_not(
        self,
        nbytes: int,
        gpu: bool,
        quiet: bool,
        room: int,
        any_request: bool,
        now: float,
    ) -> str | None:
        """Why such a job gets no grant now; None: it does."""
        running = [x for x in self._active() if x.state in (GRANTED, REVOKING)]
        on_gpu = [x for x in running if x.gpu and not x.held]
        since = now - self._seen.interactive_at
        if self._came_back and since < self.regrant_s or gpu and since < self.resume_s:
            return "an interactive request was served in the last moments"
        if quiet and (now - self._seen.request_at < self.regrant_s or any_request):
            return "waits for a quiet server"
        if quiet and on_gpu:
            return f"waits for {on_gpu[0].label}"
        if gpu and any(x.quiet for x in on_gpu):
            return "a timing measurement is running"
        if any(x.state == REVOKING for x in running):
            return "memory is being given back"
        if nbytes > room:
            return (
                f"needs {nbytes / 2**30:.1f} GiB, {max(0, room) / 2**30:.1f} GiB "
                "is free for background work"
            )
        return None

    def check(self, nbytes: int, *, gpu: bool, quiet: bool, host: Host) -> str | None:
        """Why a job like this would have to wait now (None: it would be granted), for a client that chooses which of its
        jobs to start."""
        self.note(host.interactive, host.any_request)
        with self._lock:
            return self._why_not(
                nbytes, gpu or quiet, quiet, host.room(), host.any_request, self.clock()
            )

    def _end(self, lease: Lease, reason: str) -> None:
        lease.state, lease.reason = ENDED, reason
        lease.used = lease.size = 0
        lease.stopped = False
        self._term_at.pop(lease.id, None)
        self._growing.discard(lease.id)
        ended = [x.id for x in self._leases.values() if x.state == ENDED]
        for old in ended[: -self.keep_ended]:
            del self._leases[old]
        self._changed()

    # -- the lease file ----------------------------------------------------------------------------------

    def _changed(self) -> None:
        self.version += 1
        self._publish()
        self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        rows = [
            {k: v for k, v in vars(x).items() if k not in ("used", "size")}
            for x in self._active()
        ]
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({"schema": 1, "leases": rows}))
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except OSError:
            logger.warning("lease file not written", exc_info=True)

    def _load(self) -> None:
        """Leases of jobs that outlived the last server. They keep their grant; a dead or replaced process ends its lease
        at the first ``tick``, and a revoke that was under way is finished."""
        if self.path is None:
            return
        try:
            rows = json.loads(self.path.read_text())["leases"]
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning(
                "lease file unreadable; running jobs are unknown", exc_info=True
            )
            return
        known = {f.name for f in fields(Lease)}
        for row in rows if isinstance(rows, list) else []:
            try:
                row["members"] = {int(k): int(v) for k, v in row["members"].items()}
                # a field this version does not know is no reason to forget a running job
                lease = Lease(**{k: v for k, v in row.items() if k in known})
                if lease.state not in (QUEUED, GRANTED, REVOKING):
                    raise ValueError(f"state {lease.state!r}")
                lease.promise + len(lease.id) + len(lease.label)  # types
            except (TypeError, KeyError, ValueError, AttributeError):
                # another version of the server wrote it; its job goes on without a lease
                logger.warning("a lease of the last server was not read", exc_info=True)
                self._let_go(row)
                continue
            self._leases[lease.id] = lease
            if lease.stopped:  # its client may have continued it while no server ran
                self._signal(lease, signal.SIGSTOP)
        # a job stopped by the last server goes on by the usual rule, counted from now
        self._seen.interactive_at = self.clock()

    def _let_go(self, row: Any) -> None:
        """No job may stay stopped with nobody left to continue it, also when its lease cannot be read."""
        members = (
            row.get("members") if isinstance(row, dict) and row.get("stopped") else None
        )
        for pid, start in (members if isinstance(members, dict) else {}).items():
            with contextlib.suppress(TypeError, ValueError):
                if self.processes.started(int(pid)) == int(start):
                    self.processes.signal(int(pid), signal.SIGCONT)

    def close(self) -> None:
        """The server stops: no job may stay stopped with nobody left to continue it. One its client holds stays so: another
        job of the client runs in its place, and the client is there to let it go on."""
        with self._lock:
            for lease in self._active():
                if not lease.held:
                    self._continue(lease)
