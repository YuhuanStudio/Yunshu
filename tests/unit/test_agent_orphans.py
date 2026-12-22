"""Stopping the console ends its harnesses and their children, in time; a killed console's are ended next start."""

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time

import pytest

from yunshu_common import process_group
from yunshu_console.agent import harness, manager, orphans

STUBBORN = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(60)"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _gone(pid: int) -> bool:
    for _ in range(100):
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        if not _alive(pid):
            return True
        time.sleep(0.02)
    return False


class Process:
    def __init__(self):
        self.proc = None

    async def start(self):
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            STUBBORN,
            start_new_session=True,
            stdout=asyncio.subprocess.PIPE,
        )
        await self.proc.stdout.readline()

    async def close(self):
        await harness.stop_tree(self.proc)


class Adapter:
    def create(self, spec, emit):
        return Process()


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("YUNSHU_AGENT_ROOTS", str(tmp_path))


async def test_shutdown_ends_stubborn_harnesses_together(tmp_path):
    mgr = manager.AgentManager({"fake": Adapter()})
    args = {
        "harness": "fake",
        "project": str(tmp_path),
        "model": "m",
        "engine_url": "u",
    }
    pids = [(await mgr.create(dict(args))).process.proc.pid for _ in range(2)]
    assert [r["pid"] for r in json.loads(orphans.default_path().read_text())] == pids
    start = time.monotonic()
    await mgr.shutdown()
    assert time.monotonic() - start < 5
    assert all(_gone(p) for p in pids)
    assert json.loads(orphans.default_path().read_text()) == []


async def test_children_of_an_exited_leader_are_ended():
    code = (
        "import subprocess,sys; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
        "stdout=subprocess.DEVNULL); print(p.pid, flush=True)"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        code,
        start_new_session=True,
        stdout=asyncio.subprocess.PIPE,
    )
    kid = int(await proc.stdout.readline())
    await proc.wait()
    await harness.stop_tree(proc)
    assert _gone(kid)


def test_the_next_start_ends_what_a_killed_console_left(tmp_path):
    def spawn():
        return subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )

    dead_owner = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_owner.wait()
    left, reused, theirs = spawn(), spawn(), spawn()
    try:
        path = tmp_path / "running.json"
        rows = [
            {
                "pid": left.pid,
                "started": orphans._started(left.pid),
                "owner": dead_owner.pid,
            },
            {"pid": reused.pid, "started": "another time", "owner": dead_owner.pid},
            {
                "pid": theirs.pid,
                "started": orphans._started(theirs.pid),
                "owner": os.getppid(),
            },
        ]
        path.write_text(json.dumps(rows))
        assert orphans.sweep(path) == 1
        assert left.wait(5) != 0
        assert reused.poll() is None and theirs.poll() is None
        assert [r["pid"] for r in json.loads(path.read_text())] == [theirs.pid]
    finally:
        for p in (left, reused, theirs):
            p.kill()
            p.wait()


async def test_a_group_is_swept_when_the_exit_is_noticed_and_never_later(monkeypatch):
    code = (
        "import subprocess,sys; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']);"
        "print(p.pid, flush=True)"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        code,
        start_new_session=True,
        stdout=asyncio.subprocess.PIPE,
    )
    watch = process_group.watch(proc)
    kid = int(await proc.stdout.readline())  # the child keeps the pipe open
    await asyncio.wait_for(watch, 5)
    assert _gone(kid)
    sent = []
    monkeypatch.setattr(os, "killpg", lambda *a: sent.append(a))
    await harness.stop_tree(proc)
    assert sent == []  # the number may belong to someone else by now
