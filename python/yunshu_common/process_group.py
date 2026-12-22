"""End a child that leads its own process group, together with what it started.

A group id is its leader's pid. Once the leader is gone and the group is empty, the system may give that number to
an unrelated process, so the group is swept when the exit is noticed and never signalled after that.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal

_POLL_S = 0.25
_SWEPT = "_yunshu_group_swept"


def _signal(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, sig)


def _sweep(proc: asyncio.subprocess.Process) -> None:
    if not getattr(proc, _SWEPT, False):
        setattr(proc, _SWEPT, True)
        _signal(proc.pid, signal.SIGKILL)


async def _exited(proc: asyncio.subprocess.Process, timeout: float) -> bool:
    # not ``proc.wait()``: that also waits for the pipes, which a child of the leader may still hold
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while proc.returncode is None and loop.time() < end:
        await asyncio.sleep(0.02)
    return proc.returncode is not None


def watch(proc: asyncio.subprocess.Process) -> asyncio.Task[None]:
    """Sweep the group when the leader exits by itself; keep the task referenced until then."""

    async def run() -> None:
        while proc.returncode is None:
            await asyncio.sleep(_POLL_S)
        _sweep(proc)

    return asyncio.create_task(run())


async def stop(proc: asyncio.subprocess.Process, grace: float, after: float) -> None:
    """SIGTERM, ``grace`` seconds, then SIGKILL; children the leader left behind are killed too."""
    if proc.returncode is None and not getattr(proc, _SWEPT, False):
        _signal(proc.pid, signal.SIGTERM)
        await _exited(proc, grace)
    _sweep(proc)
    await _exited(proc, after)
