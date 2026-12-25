#!/usr/bin/env python3
"""Stall guard and status view for scripts/dev/m3run (stdlib only).

m3run_guard.py watch --stall-min M --arm TEXT -- KILL_ARGV...
    copies stdin (the remote job's merged output) to stdout. Once a line contains TEXT, silence for M
    minutes runs KILL_ARGV (m3run's remote kill by pid) and exits 124. M <= 0 disables the guard.
m3run_guard.py status
    reads the output of `m3run --status` on stdin and prints the lock holder and the queue; a queued job whose
    client is gone (client_gone) is marked as an orphan.
m3run_guard.py client-gone --recorded PPID --current PPID
    exit 0 when a remote job's client is gone (client_gone), 1 otherwise. The running-job watcher in m3run calls
    it every few seconds on the helper; when it returns 0 the watcher kills the job's tree and the job exits
    CLIENT_GONE_EXIT.
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

STALL_EXIT = 124
CLIENT_GONE_EXIT = 76  # a running remote job whose client vanished: its tree was killed by pid (see m3run)
DEFAULT_STALL_MIN = 15.0
POLL_S = 1.0
CMD_CHARS = 160
NOTHING_RAN_CODES = (
    4,
    5,
)  # pytest: 4 = usage error / file not found, 5 = no tests collected
TAIL_SCAN_LINES = 200
ONE_ARG_MESSAGE = (
    "m3run: one argument holds several paths (zsh does not word-split); "
    'pass files as an array: files=(a.py b.py); m3run -- python -m pytest "${files[@]}"'
)


def is_pytest_argv(argv: Sequence[str]) -> bool:
    if not argv:
        return False
    if Path(argv[0]).name in ("pytest", "py.test"):
        return True
    return any(
        argv[i] == "-m" and argv[i + 1] == "pytest" for i in range(len(argv) - 1)
    )


def several_paths_in_one_arg(argv: Sequence[str]) -> bool:
    """Pre-ship check: a direct pytest call with one argument holding a space and a .py (a quoted file list).
    A shell string (``bash -c "cd x && python -m pytest a.py b.py"``) is split by that shell, so it is not flagged."""
    return is_pytest_argv(argv) and any(" " in a and ".py" in a for a in argv)


def mentions_pytest(argv: Sequence[str]) -> bool:
    """pytest run directly or inside a shell string: its exit 4/5 still means nothing ran."""
    return is_pytest_argv(argv) or any("pytest" in a for a in argv)


def nothing_ran_error(
    argv: Sequence[str], exit_code: int, output_tail: str
) -> str | None:
    """Loud message when a quoted file list was passed or pytest ran nothing (exit 4/5); else None."""
    if several_paths_in_one_arg(argv):
        return ONE_ARG_MESSAGE
    if exit_code in NOTHING_RAN_CODES and mentions_pytest(argv):
        msg = f"m3run: NOTHING RAN (pytest exit {exit_code}) — this is not a pass"
        detail = next(
            (
                line.strip()
                for line in reversed(output_tail.splitlines())
                if "not found" in line or "ERROR" in line
            ),
            None,
        )
        return msg + (f"\n  pytest: {detail}" if detail else "")
    if exit_code != 0:
        return None
    if not mentions_pytest(argv):
        # a script may still have run pytest inside: its final counts are unmistakable, other lines are not
        bad = hidden_failure(output_tail, FAILED_COUNTS)
        return (
            f"{HIDDEN} (the command ran pytest and dropped its status) — this is not a pass\n  pytest: {bad}"
            + WAY_OUT
            if bad
            else None
        )
    # exit 0. pytest's own status is trusted when m3run ran pytest itself; behind a shell string it is the last command's (``| tail``), so
    # what pytest printed decides
    seen = pytest_summary_seen(argv, output_tail)
    bad = None if is_pytest_argv(argv) else hidden_failure(output_tail)
    if bad and (
        seen or not bad.startswith("ERROR: ")
    ):  # "ERROR: ": a usage error, so nothing ran
        return (
            f"{HIDDEN} (a pipe or a wrapper dropped pytest's status) — this is not a pass\n  pytest: {bad}"
            + WAY_OUT
        )
    if not seen:
        return "m3run: NOTHING RAN (exit 0 but no pytest summary with passed tests in the output) — this is not a pass"
    return None


HIDDEN = "m3run: FAILURES HIDDEN BY THE COMMAND'S EXIT 0"
WAY_OUT = "\n  a run that is meant to fail, or an old log, must not print pytest's own lines: send them to a file"
SUMMARY_LINE = re.compile(r"\b\d+ passed\b")
COLLECTED_LINE = re.compile(
    r"^(?:=+ )?(?:\d+/)?[1-9]\d* tests? collected\b(?!.*\berrors?\b)"
)
# pytest's own lines that say a run was not clean: its final counts, the short summary, a cut-off run, this repo's skip budget
FAILED_COUNTS = re.compile(
    r"^(?:=+ )?(?:\d+ [a-z]+, )*[1-9]\d* (?:failed|errors?)\b.* in [\d.]+s"
)
FAILURE_LINE = re.compile(
    FAILED_COUNTS.pattern + r"|^(?:FAILED|ERROR) \S"
    r"|^ERROR: "
    r"|^!* ?(?:Interrupted|stopping after \d+ failures)\b"
    r"|SKIP BUDGET EXCEEDED"
)


def hidden_failure(output: str, pattern: re.Pattern = FAILURE_LINE) -> str | None:
    """The first line of pytest's output, anywhere in it, that says a run was not clean, or None."""
    for line in output.splitlines():
        if pattern.search(line.strip()):
            return line.strip()
    return None


def pytest_summary_seen(argv: Sequence[str], output_tail: str) -> bool:
    """True when the output ends with a pytest summary that counts passed tests. A collect-only run has none: called directly its exit
    status is enough (``-qq`` prints no summary at all), behind a wrapper it must show a clean count of collected tests."""
    lines = output_tail.splitlines()[-TAIL_SCAN_LINES:]
    if any(
        "--collect-only" in a or re.search(r"(?:^|\s)--co(?:\s|$)", a) for a in argv
    ):
        return is_pytest_argv(argv) or any(
            COLLECTED_LINE.search(line.strip()) for line in lines
        )
    return any(SUMMARY_LINE.search(line) for line in lines)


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


def client_gone(recorded_ppid: int | None, current_ppid: int | None) -> bool:
    """True when a queued remote job's client is gone. The job's parent is the sshd session that spawned its
    remote shell; when that session dies the job is reparented (to pid 1), so its ppid no longer matches the one
    recorded at queue time. Unknown values are not evidence, so they give False. Mirrored by client_gone() in the
    remote wrapper of scripts/dev/m3run."""
    if recorded_ppid is None or current_ppid is None:
        return False
    return current_ppid <= 1 or current_ppid != recorded_ppid


# Models on the helper are a cache (12-25: its disk was full, 155 GB of it ours, several checkpoints twice). One real copy
# per checkpoint: a source under one of these folders is kept at <folder>/<name>, and <name> is a link to it, so a job that
# names the basename and a test that reads the folder find the same bytes. The sync keeps the cache under the limit: a
# missing checkpoint makes room first by removing the least recently used ones (the stamp a sync writes) that no job has
# pinned. These functions run on the helper too (m3run sends this file to its python3), so: standard library only.
MODEL_FOLDERS = ("tiny", "mlx-community")
CACHE_LIMIT_GIB = 40.0  # the helper's models directory; M3_LIMIT_GB overrides
KEEP_MODELS = ("Qwen3.5-0.8B-MLX-bf16",)  # never evicted, as nothing under tiny/ is
WEIGHTS = (".safetensors", ".npz", ".gguf", ".bin")
# unit tests read the tokenizer of these (no weights): only their weights leave the helper
KEEP_TOKENIZERS = ("gemma-4-e2b-it-4bit", "Qwen2.5-3B-Instruct-4bit")
PIN_S = 86400
LIMIT_EXIT = 77


def place_of(source: str, rel: str) -> tuple[str, str]:
    """``(real, link)`` under the helper's models directory for ``source`` synced as ``rel`` (link may be empty)."""
    path = Path(source)
    folder, name = path.parent.name, path.name
    if folder in MODEL_FOLDERS and rel in (name, f"{folder}/{name}"):
        return f"{folder}/{name}", name
    return rel, ""


def tree_bytes(path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.lstat(os.path.join(root, f)).st_size
    return total


def _stamp(models: Path, rel: str) -> Path:
    return models / ".stamps" / rel.replace("/", "__")


def _has_weights(d: Path) -> bool:
    return any(f.name.endswith(WEIGHTS) for f in d.rglob("*"))


def _evictable(models: Path) -> list[str]:
    """Checkpoints with weights that may go, least recently used first."""
    found = []
    for d in [*models.iterdir(), *(models / "mlx-community").glob("*")]:
        rel = d.relative_to(models).as_posix()
        if d.is_symlink() or not d.is_dir() or rel in MODEL_FOLDERS:
            continue
        if rel.startswith(".") or d.name in KEEP_MODELS:
            continue
        if not _has_weights(d):
            continue
        stamp = _stamp(models, rel)
        found.append(((stamp if stamp.exists() else d).stat().st_mtime, rel))
    return [rel for _, rel in sorted(found)]


def _pinned(pins: Path, now: float) -> set[str]:
    names: set[str] = set()
    for pin in pins.glob("*"):
        if now - pin.stat().st_mtime < PIN_S:
            names.update(pin.read_text().split())
    return names


def remove_model(models: Path, rel: str) -> None:
    if rel in KEEP_TOKENIZERS:
        for f in (models / rel).rglob("*"):
            if f.name.endswith(WEIGHTS):
                f.unlink()
        _stamp(models, rel).unlink(missing_ok=True)
        return
    shutil.rmtree(models / rel)
    for link in [p for p in models.iterdir() if p.is_symlink()]:
        if os.readlink(link) == rel:
            link.unlink()
    _stamp(models, rel).unlink(missing_ok=True)


def place(repo, real, link, incoming, limit_gib, job) -> int:
    """Before a checkpoint is copied to ``real``: pin it for ``job``, move a plain ``link`` copy there, make room."""
    models = Path(repo) / ".m3-home" / "models"
    pins = Path(repo) / ".m3-home" / "pins"
    (models / real).parent.mkdir(parents=True, exist_ok=True)
    pins.mkdir(parents=True, exist_ok=True)
    (models / ".stamps").mkdir(exist_ok=True)
    with open(pins / job, "a") as pin:
        pin.write(f"{real}\n")
    if link:
        plain = models / link
        if plain.is_dir() and not plain.is_symlink():
            if (models / real).is_dir():
                shutil.rmtree(plain)
            else:
                plain.rename(models / real)
    if not (models / real).is_dir() or not _has_weights(models / real):
        pinned = _pinned(pins, time.time())
        total, limit = tree_bytes(models), int(limit_gib * 2**30)
        for rel in _evictable(models):
            if total + incoming <= limit:
                break
            if rel in pinned:
                continue
            size = tree_bytes(models / rel)
            remove_model(models, rel)
            total -= size
            print(
                f"m3run: removed {rel} ({size / 2**30:.1f} GiB, least recently used) from the helper",
                file=sys.stderr,
            )
        if total + incoming > limit and not real.startswith("tiny/"):
            left = ", ".join(sorted(pinned)) or "nothing pinned"
            print(
                f"m3run: {real} ({incoming / 2**30:.1f} GiB) does not fit the helper's {limit_gib:g} GiB model cache "
                f"({total / 2**30:.1f} GiB stay; in use: {left})",
                file=sys.stderr,
            )
            return LIMIT_EXIT
        (models / real).mkdir(parents=True, exist_ok=True)
    if link:
        if (models / link).is_symlink():
            (models / link).unlink()
        (models / link).symlink_to(real)
    _stamp(models, real).touch()
    return 0


def drop(repo, names) -> None:
    """Remove checkpoints a finished run will not need again (those a job has pinned stay)."""
    models = Path(repo) / ".m3-home" / "models"
    pinned = _pinned(Path(repo) / ".m3-home" / "pins", time.time())
    for name in names:
        path = models / name
        rel = os.readlink(path) if path.is_symlink() else name
        if (
            rel in pinned
            or name in KEEP_MODELS
            or rel.startswith("tiny/")
            or not (models / rel).is_dir()
        ):
            continue
        remove_model(models, rel)
        print(f"m3run: removed {rel} from the helper", file=sys.stderr)


def limit_gib() -> float:
    return float(os.environ.get("M3_LIMIT_GB") or CACHE_LIMIT_GIB)


def _place_of_main(rest: list[str]) -> int:
    source, rel = rest
    real, link = place_of(source, rel)
    print(real, link or "-", tree_bytes(source), limit_gib(), sep="\t")
    return 0


def _place_main(rest: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="m3run_guard.py place")
    for flag in ("--repo", "--real", "--job"):
        parser.add_argument(flag, required=True)
    parser.add_argument("--link", default="")
    parser.add_argument("--incoming", type=int, required=True)
    parser.add_argument("--limit", type=float, required=True)
    o = parser.parse_args(rest)
    link = "" if o.link == "-" else o.link
    return place(o.repo, o.real, link, o.incoming, o.limit, o.job)


def _pid_arg(value: str) -> int | None:
    return int(value) if value.isdigit() else None


def _client_gone_main(rest: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="m3run_guard.py client-gone")
    parser.add_argument("--recorded", required=True)
    parser.add_argument("--current", required=True)
    opts = parser.parse_args(rest)
    return 0 if client_gone(_pid_arg(opts.recorded), _pid_arg(opts.current)) else 1


def _age(seconds: int) -> str:
    seconds = max(0, seconds)
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def _head(job: Job) -> str:
    sha = job.fields.get("sha")
    return f"  head {sha}" if sha else ""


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
        out.append(f"  worktree: {job.fields.get('wt', '?')}{_head(job)}")
        out.append(f"  command: {_cmd(job)}")
    out.append(f"queued: {len(queued)}")
    for i, job in enumerate(queued, 1):
        queued_at = job.number("queued")
        waited = _age(now - queued_at) if queued_at is not None else "?"
        orphan = client_gone(job.number("client"), job.number("ppid"))
        tag = (
            "  ORPHAN: client gone, it abandons itself on its next lock attempt"
            if orphan
            else ""
        )
        out.append(
            f"  {i}. waiting {waited}  worktree: {job.fields.get('wt', '?')}{_head(job)}{tag}"
        )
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


def _argv_after_dashes(rest: list[str]) -> list[str]:
    return rest[rest.index("--") + 1 :] if "--" in rest else rest


def _check_args_main(rest: list[str]) -> int:
    if several_paths_in_one_arg(_argv_after_dashes(rest)):
        print(ONE_ARG_MESSAGE, file=sys.stderr)
        return 2
    return 0


def _nothing_ran_main(rest: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="m3run_guard.py nothing-ran")
    parser.add_argument("--rc", type=int, required=True)
    parser.add_argument("--tail-file", required=True)
    if "--" not in rest:
        parser.error("expected: --rc N --tail-file F -- CMD ARGS...")
    cut = rest.index("--")
    opts = parser.parse_args(rest[:cut])
    with open(opts.tail_file, encoding="utf-8", errors="replace") as fh:
        tail = fh.read()  # all of it: a job may hold several test runs
    msg = nothing_ran_error(rest[cut + 1 :], opts.rc, tail)
    if msg is not None:
        print(msg, file=sys.stderr)
        # m3run exits with it: a run that ran nothing, or hid a failure, is never exit 0
        return 1 if msg.startswith(HIDDEN) else NOTHING_RAN_CODES[0]
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "watch":
        return _watch_main(args[1:])
    if args and args[0] == "status":
        text = sys.stdin.read()
        sys.stdout.write(render_status(text) + "\n")
        return 0 if parse_status(text)[0] is not None else 1
    if args and args[0] == "check-args":
        return _check_args_main(args[1:])
    if args and args[0] == "nothing-ran":
        return _nothing_ran_main(args[1:])
    if args and args[0] == "place-of":
        return _place_of_main(args[1:])
    if args and args[0] == "place":
        return _place_main(args[1:])
    if args and args[0] == "drop":
        drop(args[1], args[2:])
        return 0
    if args and args[0] == "client-gone":
        return _client_gone_main(args[1:])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
