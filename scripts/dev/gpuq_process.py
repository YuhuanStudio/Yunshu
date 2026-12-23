"""Process-tree helpers of the GPU queue: signalling a job's process groups, the SIGSTOP/SIGCONT pauser and footprint sampling."""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

from gpuq_contention import job_lock
from gpuq_serving import ServingGate, timing_job
from gpuq_state import _read, _write, hold_state, paths

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify.psrun import ps_run, ps_stdout  # noqa: E402


def proc_start(pid: int | None) -> float | None:
    """When the kernel started ``pid`` (epoch seconds on macOS, boot ticks on Linux); None for no such process, a zombie, or
    a process this user may not read. The pid together with this value names one process: a pid alone is reused after a
    reboot or once the counter wraps."""
    if not pid or pid <= 0:
        return None
    if sys.platform == "darwin":
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        buf = ctypes.create_string_buffer(136)  # struct proc_bsdinfo (sys/proc_info.h)
        flavor = 3  # PROC_PIDTBSDINFO
        if lib.proc_pidinfo(pid, flavor, ctypes.c_uint64(0), buf, 136) != 136:
            return None
        sec, usec = struct.unpack_from("QQ", buf, 120)
        return sec + usec / 1e6
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else float(fields[19])
    except (OSError, IndexError, ValueError):
        return None


# A record written before ``pid_start`` existed: its process counts as the job's only if it started at the job's own start.
LEGACY_START_S = 120.0


def _present(pid: int | None) -> bool:
    """A live process of this user has the pid, though its start time could not be read. Another user's process (permission
    denied) and a zombie do not count."""
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        stat = ps_run(["ps", "-o", "stat=", "-p", str(pid)], timeout=5).stdout
    except OSError:
        return False
    except subprocess.SubprocessError:
        return True
    return not stat.strip().startswith("Z")


def job_owned(job: dict) -> bool:
    """The process ``job["pid"]`` is provably the one this job started. Only then may the queue signal it."""
    start = job.get("pid_start")
    return start is not None and proc_start(job.get("pid")) == start


def job_alive(job: dict) -> bool:
    """The job's own process still runs; a stranger that got its pid does not count. A record without ``pid_start`` is judged
    by its start time and is never signalled (``job_owned`` is False for it). A start time that cannot be read says nothing: the
    job counts as alive, so it is followed and waited for, while ``job_owned`` keeps every signal back until the next reading."""
    start, began = proc_start(job.get("pid")), job.get("started")
    if start is None:
        return _present(job.get("pid"))
    if job.get("pid_start") is not None:
        return start == job["pid_start"]
    if not began:
        return False
    return -5.0 <= start - float(began) <= LEGACY_START_S


def _tree_pgids(root_pid: int) -> set[int]:
    """Process groups of a job's process tree. A server the job starts in its own session
    (``start_new_session``) is outside the job's group, so signalling the group alone left
    it running: a "paused" job's server kept decoding and contended a timed job."""
    groups = {root_pid}
    try:
        rows = [
            tuple(map(int, line.split()))
            for line in ps_stdout(
                ["ps", "-axo", "pid=,ppid=,pgid="], timeout=5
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
        out = ps_stdout(["ps", "-axo", "pid=,pgid="], timeout=5)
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


def _sweep_group(pgid: int | None, grace_s: float = 10.0) -> list[int]:
    """SIGTERM, then SIGKILL, whatever is left in a finished job's process group.

    A shell's background children ignore SIGINT (non-interactive sh), so cancelling `ci-local` killed the shell and
    left its `pytest -n 12` running with PPID 1; the GPUQ_RC reaper missed it (sandboxed env). 2026-11-20: twice
    a cancelled job's pytest overlapped the next Flash-Next load (swap 13 -> 51 GB, one watchdog reset)."""
    if not pgid or pgid <= 1 or pgid == os.getpgid(0):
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
        if not pid or pid <= 1:
            return
        stopped = set(getattr(self, "_stopped", ()))
        if job_owned(self.job):
            groups = _tree_pgids(pid) | stopped
        elif sig == signal.SIGCONT and stopped:
            groups = stopped  # the job's first process is gone; the groups this object stopped must still continue
        else:
            return  # not provably the job's process: never signalled
        _signal_tree(pid, sig, groups)
        # a stopped tree cannot grow, so resume reaches every group the pause stopped
        self._stopped = groups if sig == signal.SIGSTOP else set()

    def pause(self, now: float, reason: str = "serving") -> None:
        if not self.paused and not job_owned(self.job):
            return  # nothing would be stopped, so no pause is recorded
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
        if (
            not getattr(self, "_stopped", None)
            and not job_owned(self.job)
            and job_alive(self.job)
        ):
            return  # its identity cannot be read now, so it would not be continued: still paused, tried again at the next poll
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
        strict = timing_job(self.job)
        if serving_ok or not gate.enabled:
            self.resume(now)
        elif self.paused:
            if gate.may_resume(now, strict=strict):
                self.resume(now)
        elif gate.is_busy(strict):
            self.pause(now)
        if self.paused:
            gate.acknowledge(self.stopped())


def _footprint_gb(root_pid: int) -> float | None:
    """Physical footprint (GB) of a job's process tree; Metal allocations count here
    but not in RSS. None when it cannot be read."""
    try:
        rows = [
            tuple(map(int, line.split()))
            for line in ps_stdout(["ps", "-axo", "pid=,ppid="], timeout=5).splitlines()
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


def start_block() -> str | None:
    """Why the daemon must start nothing new now: a restart is draining the queue, or the operator holds it."""
    if _draining():
        return "drain"
    return "hold" if hold_state() else None


def _draining() -> bool:
    """`gpuq restart` asked the daemon to start no new job until it restarts. The
    flag holds the restarting CLI's pid: a killed CLI must not stop the queue, and neither may a stranger
    that got its pid (it started after the flag was written)."""
    try:
        words = (paths.root / "drain").read_text().split()
        pid, written = int(words[0]), float(words[1]) if len(words) > 1 else None
    except (OSError, ValueError, IndexError):
        return False
    if sys.platform == "darwin" and written is not None:
        start = proc_start(pid)
        if start is not None:
            return start <= written + 1.0
    return _alive(pid)
