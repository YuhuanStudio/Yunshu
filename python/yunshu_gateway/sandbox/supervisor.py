"""Run one command with wall-clock, CPU, memory and output limits (srt gives none of these).

The command runs in its own session; on timeout, memory overrun or output overflow the whole process
tree is killed, and the session is always swept afterwards so a command cannot leave daemons behind.
Memory is the resident size of the whole tree, sampled every ``poll`` seconds: macOS does not enforce
``RLIMIT_AS``, and ``RLIMIT_NPROC`` counts every process of the user, so neither is used.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import cast

import psutil


@dataclass
class RunResult:
    stdout: bytes = b""
    stderr: bytes = b""
    return_code: int = 0
    timed_out: bool = False
    oom: bool = False  # killed for exceeding the memory limit
    output_overflow: bool = False  # killed for writing more than max_total bytes
    disk_exceeded: bool = (
        False  # killed for growing the container's files past the disk quota
    )
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    elapsed: float = 0.0
    peak_rss: int = 0
    notes: list[str] = field(default_factory=list)


LAUNCH_FAILED = "yunshu-launch-failed: "  # the launcher's stderr marker when the command cannot be executed

# The child sets its own rlimits and execs the real command. A ``preexec_fn`` would run Python code in the
# forked child of a process that holds MLX / Metal threads, which can deadlock the child (and with it the
# parent's event loop, blocked on the exec-status pipe); this launcher forks and execs in C only.
_LAUNCH = (
    "import os, resource, sys\n"
    "cpu, fsize, nofile = map(int, sys.argv[1:4])\n"
    "resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))\n"
    "resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))\n"
    "hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]\n"
    "n = nofile if hard == resource.RLIM_INFINITY else min(nofile, hard)\n"
    "resource.setrlimit(resource.RLIMIT_NOFILE, (n, hard))\n"
    "try:\n"
    "    os.execvp(sys.argv[4], sys.argv[4:])\n"
    "except OSError as e:\n"
    f"    sys.stderr.write('{LAUNCH_FAILED}' + sys.argv[4] + ': ' + e.strerror + chr(10))\n"
    "    os._exit(127)\n"
)


def with_rlimits(argv: list[str], cpu_s: int, fsize: int, nofile: int) -> list[str]:
    """``argv`` run under CPU-time, file-size and open-file limits (inherited through the exec)."""
    return [
        sys.executable,
        "-I",
        "-S",
        "-c",
        _LAUNCH,
        str(cpu_s),
        str(fsize),
        str(nofile),
        *argv,
    ]


def dir_bytes(path) -> int:
    """Bytes of the regular files under ``path`` (symlinks are not followed)."""
    total = 0
    for dp, _dn, fn in os.walk(path, followlinks=False):
        for f in fn:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(dp, f)).st_size
    return total


DISK_SAMPLE_S = 1.0  # a quota check walks the tree: not every poll


def _tree(pid: int, created: float | None = None) -> list[psutil.Process]:
    """The process and its descendants. With ``created`` (the leader's start time) a process that is not the
    leader any more (the pid was recycled after the leader was reaped) is not returned."""
    try:
        p = psutil.Process(pid)
        if created is not None and abs(p.create_time() - created) > 0.01:
            return []
        return [p, *p.children(recursive=True)]
    except psutil.Error:
        return []


def start_time(pid: int) -> float | None:
    try:
        return cast(float, psutil.Process(pid).create_time())
    except psutil.Error:
        return None


def _tree_rss(pid: int) -> int:
    total = 0
    for p in _tree(pid):
        with contextlib.suppress(psutil.Error):
            total += p.memory_info().rss
    return total


def kill_tree(pid: int, created: float | None = None) -> None:
    """Kill the session of leader ``pid``. Pass ``created`` (``start_time(pid)`` taken at launch) once the leader
    may have been reaped: a recycled pid is then not walked (psutil kills it directly). killpg is left as is: the
    group id stays reserved while any orphan lives, and an empty group is ESRCH."""
    procs = _tree(pid, created)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)  # pid is the session / group leader
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.kill()


async def _wait_exit(proc, timeout: float | None = None, poll: float = 0.01) -> None:
    """Wait until the leader exits. ``Process.wait()`` also waits for the stdio pipes to close once
    they are read, so a background child holding them open would hold the wait until that child
    exits by itself, and the sweep below would never reach it. The leader's returncode is set at
    its exit, so poll that."""
    loop = asyncio.get_running_loop()
    deadline = None if timeout is None else loop.time() + timeout
    while proc.returncode is None:
        if deadline is not None and loop.time() >= deadline:
            raise TimeoutError
        await asyncio.sleep(poll)


async def run_supervised(
    argv: list[str],
    *,
    env: dict[str, str],
    cwd: str,
    timeout: float,
    mem_bytes: int,
    per_stream: int = 64 * 1024,
    max_total: int = 1024 * 1024,
    max_file: int = 256 * 1024 * 1024,
    poll: float = 0.1,
    disk_dir: str | None = None,
    disk_bytes: int = 0,
) -> RunResult:
    res = RunResult()
    t0 = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *with_rlimits(argv, max(1, int(timeout)), max_file, 1024),
        env=env,
        cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    pid = proc.pid
    born = start_time(pid)
    got = {"total": 0}
    bufs = {"out": bytearray(), "err": bytearray()}
    killed = asyncio.Event()

    async def pump(stream, key: str) -> None:
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                return
            got["total"] += len(chunk)
            b = bufs[key]
            room = per_stream - len(b)
            if room > 0:
                b.extend(chunk[:room])
            if len(chunk) > max(room, 0):
                if key == "out":
                    res.stdout_truncated = True
                else:
                    res.stderr_truncated = True
            if got["total"] > max_total and not killed.is_set():
                res.output_overflow = True
                killed.set()
                kill_tree(pid, born)

    async def watch() -> None:
        last_disk = time.monotonic()
        while not killed.is_set():
            await asyncio.sleep(poll)
            rss = _tree_rss(pid)
            res.peak_rss = max(res.peak_rss, rss)
            if rss > mem_bytes:
                res.oom = True
                killed.set()
                kill_tree(pid, born)
                return
            if (
                disk_dir
                and disk_bytes
                and time.monotonic() - last_disk >= DISK_SAMPLE_S
            ):
                last_disk = time.monotonic()
                if await asyncio.to_thread(dir_bytes, disk_dir) > disk_bytes:
                    res.disk_exceeded = True
                    killed.set()
                    kill_tree(pid, born)
                    return

    tasks = [
        asyncio.create_task(pump(proc.stdout, "out")),
        asyncio.create_task(pump(proc.stderr, "err")),
    ]
    watcher = asyncio.create_task(watch())
    try:
        try:
            await _wait_exit(proc, timeout)
        except TimeoutError:
            res.timed_out = True
            killed.set()
            kill_tree(pid, born)
            await _wait_exit(proc)
        # whatever the command left running (daemons, background jobs) dies with the call, and
        # only then the pipes are drained (a survivor would otherwise hold them open)
        kill_tree(pid, born)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.gather(*tasks), 2.0)
    finally:
        killed.set()
        kill_tree(pid, born)  # sweep the session: nothing outlives the call
        watcher.cancel()
        for t in tasks:
            t.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.gather(watcher, *tasks, return_exceptions=True)
    res.stdout, res.stderr = bytes(bufs["out"]), bytes(bufs["err"])
    if proc.returncode == 127 and res.stderr.startswith(LAUNCH_FAILED.encode()):
        # what create_subprocess_exec raised before the launcher: the command (srt) is not there
        raise FileNotFoundError(
            res.stderr[len(LAUNCH_FAILED) :].decode(errors="replace").strip()
        )
    rc = proc.returncode if proc.returncode is not None else -9
    res.return_code = rc if rc >= 0 else 128 + (-rc)
    res.elapsed = time.monotonic() - t0
    return res
