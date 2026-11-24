"""Sandbox children get their rlimits from a launcher, never from a preexec_fn in the gateway process."""

from __future__ import annotations

import asyncio
import resource
import sys

from yunshu_gateway.sandbox import repl, supervisor


def test_launcher_applies_the_limits_and_execs_the_command():
    code = (
        "import resource;"
        "print(resource.getrlimit(resource.RLIMIT_CPU)[0],"
        " resource.getrlimit(resource.RLIMIT_FSIZE)[0],"
        " resource.getrlimit(resource.RLIMIT_NOFILE)[0])"
    )
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    want_nofile = 1024 if hard == resource.RLIM_INFINITY else min(1024, hard)
    res = asyncio.run(
        supervisor.run_supervised(
            [sys.executable, "-c", code],
            env={"PATH": "/usr/bin:/bin"},
            cwd="/tmp",
            timeout=7,
            mem_bytes=1 << 30,
            max_file=4096,
        )
    )
    assert res.return_code == 0, res.stderr
    assert res.stdout.split() == [b"7", b"4096", str(want_nofile).encode()]


def test_no_child_is_started_with_a_preexec_fn(monkeypatch):
    seen: list[dict] = []
    real = asyncio.create_subprocess_exec

    async def spy(*args, **kw):
        seen.append(kw)
        return await real(*args, **kw)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy)
    asyncio.run(
        supervisor.run_supervised(
            [sys.executable, "-c", "pass"],
            env={"PATH": "/usr/bin:/bin"},
            cwd="/tmp",
            timeout=5,
            mem_bytes=1 << 30,
        )
    )
    assert seen and all("preexec_fn" not in kw for kw in seen)
    assert callable(repl.with_rlimits)


def test_the_command_is_run_by_name_through_the_environments_path():
    res = asyncio.run(
        supervisor.run_supervised(
            ["echo", "hello"],
            env={"PATH": "/usr/bin:/bin"},
            cwd="/tmp",
            timeout=5,
            mem_bytes=1 << 30,
        )
    )
    assert res.stdout.strip() == b"hello"
