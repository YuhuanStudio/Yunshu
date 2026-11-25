"""Process-tree helpers of the GPU queue: signalling a job's process groups, the SIGSTOP/SIGCONT pauser and footprint sampling."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from pathlib import Path

from gpuq_contention import job_lock
from gpuq_serving import ServingGate
from gpuq_state import _read, _write, paths


def _tree_pgids(root_pid: int) -> set[int]:
    """Process groups of a job's process tree. A server the job starts in its own session
    (``start_new_session``) is outside the job's group, so signalling the group alone left
    it running: a "paused" job's server kept decoding and contended a timed job."""
    groups = {root_pid}
    try:
        rows = [
            tuple(map(int, line.split()))
            for line in subprocess.check_output(
                ["ps", "-axo", "pid=,ppid=,pgid="], text=True, timeout=5
            ).splitlines()
        ]
    except Exception:  # noqa: BLE001
        return groups
    tree = {root_pid}
    while True:
        grown = tree | {pid for pid, ppid, _ in rows if ppid in tree}
        if grown == tree:
            break
        tree = grown
    groups |= {pgid for pid, _, pgid in rows if pid in tree}
    own = os.getpgid(0)
    return {g for g in groups if g > 1 and g != own}


def _group_pids(pgid: int) -> list[int]:
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,pgid="], text=True, timeout=5
        )
    except Exception:  # noqa: BLE001
        return []
    me = os.getpid()
    return [
        pid
        for pid, g in (
            tuple(map(int, line.split())) for line in out.splitlines() if line.strip()
        )
        if g == pgid and pid != me
    ]


def _sweep_group(pgid: int, grace_s: float = 10.0) -> list[int]:
    """SIGTERM, then SIGKILL, whatever is left in a finished job's process group.

    A shell's background children ignore SIGINT (non-interactive sh), so cancelling `ci-local` killed the shell and
    left its `pytest -n 12` running with PPID 1; the GPUQ_RC reaper missed it (sandboxed env). 2026-11-20: twice
    a cancelled job's pytest overlapped the next Flash-Next load (swap 13 -> 51 GB, one watchdog reset)."""
    if pgid <= 1 or pgid == os.getpgid(0):
        return []
    pids = _group_pids(pgid)
    if not pids:
        return []
    for sig in (signal.SIGCONT, signal.SIGTERM):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)
    end = time.time() + grace_s
    while time.time() < end and _group_pids(pgid):
        time.sleep(0.2)
    if _group_pids(pgid):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)
    return pids


def _signal_tree(root_pid: int, sig: int, groups: set[int] | None = None) -> set[int]:
    """Signal every process group of the job's tree; returns the groups signalled."""
    groups = _tree_pgids(root_pid) if groups is None else groups
    for g in groups:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(g, sig)
    return groups


class Pauser:
    """SIGSTOP / SIGCONT of one job's process groups (its own and any its children
    started in new sessions), plus the pause-interval log."""

    def __init__(self, job: dict, path: Path) -> None:
        self.job, self.path = job, path
        self.pauses: list[list[float | None]] = [list(p) for p in job.get("pauses", [])]

    @property
    def paused(self) -> bool:
        return bool(self.pauses) and self.pauses[-1][1] is None

    def total(self, now: float) -> float:
        return sum((p[1] if p[1] is not None else now) - p[0] for p in self.pauses)

    def _save(self) -> None:
        self.job["pauses"] = self.pauses
        self.job["paused"] = self.paused
        with job_lock(self.path):
            data = _read(
                self.path
            )  # merge: never clobber a cancel flag the CLI set meanwhile
            data.update(
                pauses=self.pauses,
                paused=self.paused,
                pause_reason=self.job.get("pause_reason"),
            )
            _write(self.path, data)
        _write(paths.logs / f"{self.job['id']}.pauses.json", {"pauses": self.pauses})

    def _signal(self, sig: int) -> None:
        pid = self.job.get("pid")
        if pid and pid > 1:  # only ever the job's own process tree
            groups = _tree_pgids(pid) | set(getattr(self, "_stopped", ()))
            _signal_tree(pid, sig, groups)
            # a stopped tree cannot grow, so resume reaches every group the pause stopped
            self._stopped = groups if sig == signal.SIGSTOP else set()

    def pause(self, now: float, reason: str = "serving") -> None:
        self.job["pause_reason"] = reason
        if self.paused:
            self._save()
            return
        self.pauses.append([now, None])
        self._save()  # record first, so a crash leaves a visible open interval
        self._signal(signal.SIGSTOP)

    def resume(self, now: float) -> None:
        if not self.paused:
            return
        self.pauses[-1][1] = now
        self.job["pause_reason"] = None
        self._signal(signal.SIGCONT)
        self._save()

    def stopped(self) -> bool:
        """All known process-group members stopped; unknown state never acknowledges."""
        try:
            import psutil

            pid = self.job["pid"]
            members = [p for p in psutil.process_iter() if os.getpgid(p.pid) == pid]
            return bool(members) and all(
                p.status() in (psutil.STATUS_STOPPED, psutil.STATUS_ZOMBIE)
                for p in members
            )
        except Exception:  # unknown process state fails closed
            return False

    def step(self, gate: ServingGate, serving_ok: bool, now: float) -> None:
        """Stop on production traffic; continue after the idle-resume window."""
        if self.paused and self.job.get("pause_reason") == "overrun":
            return  # gpuq_overrun owns this pause (memory overrun while swapping); it resumes after its hold
        if serving_ok or not gate.enabled:
            self.resume(now)
        elif self.paused:
            if gate.may_resume(now):
                self.resume(now)
        elif gate.busy:
            self.pause(now)
        if self.paused:
            gate.acknowledge(self.stopped())


def _footprint_gb(root_pid: int) -> float | None:
    """Physical footprint (GB) of a job's process tree; Metal allocations count here
    but not in RSS. None when it cannot be read."""
    import ctypes

    try:
        rows = [
            tuple(map(int, line.split()))
            for line in subprocess.check_output(
                ["ps", "-axo", "pid=,ppid="], text=True, timeout=5
            ).splitlines()
        ]
        tree = {root_pid}
        while True:
            grown = tree | {pid for pid, ppid in rows if ppid in tree}
            if grown == tree:
                break
            tree = grown
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        buf = (ctypes.c_uint64 * 32)()  # rusage_info_v2: phys_footprint is field 9
        total = 0
        for pid in tree:
            if lib.proc_pid_rusage(pid, 2, ctypes.byref(buf)) == 0:
                total += buf[9]
        return total / 1e9
    except Exception:  # noqa: BLE001
        return None


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _draining() -> bool:
    """`gpuq restart` asked the daemon to start no new job until it restarts. The
    flag holds the restarting CLI's pid: a killed CLI must not stop the queue."""
    try:
        pid = int((paths.root / "drain").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return False
    return _alive(pid)
