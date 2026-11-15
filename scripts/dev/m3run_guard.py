#!/usr/bin/env python3
"""Stall guard and status view for scripts/dev/m3run (stdlib only).

m3run_guard.py watch --stall-min M --arm TEXT -- KILL_ARGV...
    copies stdin (the remote job's merged output) to stdout. Once a line contains TEXT, silence for M
    minutes runs KILL_ARGV (m3run's remote kill by pid) and exits 124. M <= 0 disables the guard.
m3run_guard.py status
    reads the output of `m3run --status` on stdin and prints the lock holder and the queue.
"""

from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import IO

STALL_EXIT = 124
DEFAULT_STALL_MIN = 15.0
POLL_S = 1.0
CMD_CHARS = 160


class IdleClock:
    """Silence timer for the remote job's output. Disarmed until the arm marker has been seen."""

    def __init__(
        self, limit_s: float, now: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit_s = limit_s
        self._now = now
        self._last: float | None = None

    @property
    def armed(self) -> bool:
        return self._last is not None

    def arm(self) -> None:
        self._last = self._now()

    def touch(self) -> None:
        if self._last is not None:
            self._last = self._now()

    def idle_s(self) -> float:
        return 0.0 if self._last is None else self._now() - self._last

    def stalled(self) -> bool:
        return self.limit_s > 0 and self.armed and self.idle_s() >= self.limit_s


def pump(stream: IO[str], out: queue.Queue) -> None:
    """Feed lines from stream into out; a None item marks end of stream."""
    try:
        for line in iter(stream.readline, ""):
            out.put(line)
    finally:
        out.put(None)


def watch(
    lines: queue.Queue,
    clock: IdleClock,
    arm_text: str,
    out: IO[str],
    on_stall: Callable[[float], None],
    poll_s: float = POLL_S,
) -> int:
    """Echo lines until end of stream (0) or until the armed job goes silent (STALL_EXIT)."""
    while True:
        try:
            line = lines.get(timeout=poll_s)
        except queue.Empty:
            if clock.stalled():
                on_stall(clock.idle_s())
                return STALL_EXIT
            continue
        if line is None:
            return 0
        out.write(line)
        out.flush()
        if arm_text in line:
            clock.arm()
        else:
            clock.touch()


@dataclass
class Job:
    name: str
    fields: dict[str, str] = field(default_factory=dict)
    alive: bool | None = None

    @property
    def state(self) -> str:
        return self.fields.get("state", "?")

    @property
    def has_lock(self) -> bool:
        return self.fields.get("lock") == "1"

    def number(self, key: str) -> int | None:
        value = self.fields.get(key, "")
        return int(value) if value.isdigit() else None


def parse_status(text: str) -> tuple[int | None, list[Job]]:
    """Parse `now=<epoch>` then `## <record>` blocks of key=value lines (+ `alive=0|1`)."""
    now: int | None = None
    jobs: list[Job] = []
    current: Job | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("## "):
            current = Job(name=line[3:].strip())
            jobs.append(current)
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        if current is None:
            if key == "now" and value.isdigit():
                now = int(value)
            continue
        if key == "alive":
            current.alive = value == "1"
        else:
            current.fields[key] = value
    return now, jobs


def _age(seconds: int) -> str:
    seconds = max(0, seconds)
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def _cmd(job: Job) -> str:
    text = job.fields.get("cmd", "?")
    return text if len(text) <= CMD_CHARS else text[: CMD_CHARS - 3] + "..."


def render_status(text: str) -> str:
    now, jobs = parse_status(text)
    if now is None:
        return "m3run: no status from the helper (unreachable, or no Yunshu checkout there)"
    holders = [j for j in jobs if j.state == "running" and j.has_lock and j.alive]
    queued = sorted(
        (j for j in jobs if j.state == "queued" and j.alive),
        key=lambda j: j.number("queued") or 0,
    )
    nolock = [j for j in jobs if j.state == "running" and not j.has_lock and j.alive]
    stale = [j for j in jobs if j.alive is not True]

    out: list[str] = []
    if not holders:
        out.append("lock: free")
    for job in holders:
        started = job.number("started")
        age = _age(now - started) if started is not None else "?"
        out.append(f"lock: held by pid {job.fields.get('pid', '?')}, running {age}")
        out.append(f"  worktree: {job.fields.get('wt', '?')}")
        out.append(f"  command: {_cmd(job)}")
    out.append(f"queued: {len(queued)}")
    for i, job in enumerate(queued, 1):
        queued_at = job.number("queued")
        waited = _age(now - queued_at) if queued_at is not None else "?"
        out.append(f"  {i}. waiting {waited}  worktree: {job.fields.get('wt', '?')}")
        out.append(f"     command: {_cmd(job)}")
    if nolock:
        out.append(f"no-lock jobs running: {len(nolock)}")
        for job in nolock:
            out.append(f"  pid {job.fields.get('pid', '?')}  {_cmd(job)}")
    if stale:
        out.append(
            f"stale records (process gone): {len(stale)} (ignored; m3run removes them on exit)"
        )
    return "\n".join(out)


def _stall(idle_s: float, limit_min: float, kill_argv: Sequence[str]) -> None:
    print(
        f"m3run: STALLED: no output for {idle_s / 60:.1f} min (limit {limit_min:g} min); "
        "killing the remote job's process tree by pid",
        file=sys.stderr,
    )
    subprocess.run(list(kill_argv), check=False)


def _watch_main(rest: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="m3run_guard.py watch")
    parser.add_argument("--stall-min", type=float, default=DEFAULT_STALL_MIN)
    parser.add_argument("--arm", required=True)
    if "--" not in rest:
        parser.error("expected: --stall-min M --arm TEXT -- KILL_ARGV...")
    cut = rest.index("--")
    opts = parser.parse_args(rest[:cut])
    kill_argv = rest[cut + 1 :]
    if not kill_argv:
        parser.error("KILL_ARGV is empty")
    lines: queue.Queue = queue.Queue()
    threading.Thread(target=pump, args=(sys.stdin, lines), daemon=True).start()
    clock = IdleClock(opts.stall_min * 60)
    return watch(
        lines,
        clock,
        opts.arm,
        sys.stdout,
        lambda idle: _stall(idle, opts.stall_min, kill_argv),
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "watch":
        return _watch_main(args[1:])
    if args and args[0] == "status":
        text = sys.stdin.read()
        sys.stdout.write(render_status(text) + "\n")
        return 0 if parse_status(text)[0] is not None else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
