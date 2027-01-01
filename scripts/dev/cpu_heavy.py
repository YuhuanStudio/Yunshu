#!/usr/bin/env python3
"""Run a CPU-heavy command (a Playwright full suite, a vite build, a local test fan-out) so that it cannot hold the GPU idle or disturb a timing job.

    scripts/dev/cpu-heavy [--label NAME] [--wait-for-measuring] [--max-wait-min N] -- COMMAND ARGS...

The command runs at macOS background QoS (``taskpolicy -b``: efficiency cores, throttled I/O) and nice 10. gpuq's CPU sampler does not count a process
niced to 10 or more as foreign load, so a frontend suite neither delays the admission of a timing job (the first version HELD timing jobs for a live holder:
the M5 sat idle with ten p5 jobs queued) nor trips ADMISSION. The holder record in ``$GPUQ_DIR/cpu-heavy`` is attribution (and carries the command's process group).
Background QoS is NOT quiet for a host-bound decode though (D9, W-GENGAP: a cpu-heavy build swung Qwen3-Omni reps 61-90 tok/s while gpuq said quiet): while a timing
(``--quiet``) job is measuring, the wrapper STOPS its command's process group (SIGSTOP) and continues it when no timing job runs, so the two never overlap; the sampler
also counts niced CPU in a timing job's measurement (``niced_cpu_pct``). Every finished command is one line of ``cpu-heavy/history.jsonl`` (start, end, seconds paused).
``--wait-for-measuring`` additionally waits while a timing job runs (the strict mode; exit 75 after ``--max-wait-min``).

A Playwright command (``playwright``, ``browser-shards.mjs`` or ``test:browser`` in the command) runs as TWO passes (``--no-split`` disables): the specs of
``frontend/browser/timing-specs.ts`` (frame counts, layout stability, motion: they record too few frames on E-cores, 171-175 against 300 required) run at
NORMAL priority as a gpuq JOB (``PLAYWRIGHT_PASS=timing``): a quiet (``--quiet``) host-exclusive job of 6 GB declared memory, its own timeout
(``--timing-timeout-min``, default 30) and the caller's priority (``--priority``, default 5), so the scheduler slots it BETWEEN timing jobs like any other quiet
job and it never overlaps a measuring one. (Polling for a gap starved: the M5 runs timing jobs back to back, one pass waited 47+ min.) Everything else runs
at background QoS right away (``PLAYWRIGHT_PASS=rest``), first, so the GPU never waits for it. If gpuq cannot be reached the timing pass falls back to the
strict wait (exit 75 after ``--max-wait-min``).

Exit status: COMMAND's own (a split run: the first non-zero of the two passes).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

POLL_S = 15.0
BACKGROUND = [
    "nice",
    "-n",
    "10",
    "taskpolicy",
    "-b",
]  # E-cores + throttled I/O + nice 10: invisible to gpuq's foreign-CPU sampler


def root() -> Path:
    return Path(os.environ.get("GPUQ_DIR") or host.GPUQ_DIR_DEFAULT)


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError, TypeError):
        return False
    return True


def holders(base: Path | None = None) -> list[dict]:
    """The live CPU-heavy commands; a record whose process is gone is removed."""
    d = (base or root()) / "cpu-heavy"
    out = []
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            rec = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if _alive(rec.get("pid")):
            out.append(rec)
        else:
            if rec.get(
                "pgid"
            ):  # the wrapper died (SIGKILL) possibly while it held its command stopped for a timing job: never leave it frozen
                with contextlib.suppress(OSError):
                    os.killpg(int(rec["pgid"]), signal.SIGCONT)
            f.unlink(missing_ok=True)
    return out


def measuring(base: Path | None = None) -> list[dict]:
    """The timing jobs running on the M5 right now (gpuq ``--quiet`` jobs in state running)."""
    out = []
    for f in sorted(((base or root()) / "jobs").glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if (
            d.get("state") == "running"
            and d.get("quiet")
            and d.get("device", "m5") in ("m5", "any")
            and _alive(d.get("pid"))
        ):
            out.append(
                {
                    "id": d.get("id"),
                    "label": d.get("label"),
                    "started": d.get("started"),
                }
            )
    return out


def history_append(base: Path, row: dict) -> None:
    """One line per finished cpu-heavy command (``cpu-heavy/history.jsonl``): which numbers ran beside background work is answerable afterwards."""
    with contextlib.suppress(OSError):
        with (base / "cpu-heavy" / "history.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")


def run_managed(
    cmd: list[str],
    env: dict | None = None,
    *,
    base: Path | None = None,
    poll_s: float = 1.0,
    rec: Path | None = None,
    label: str = "",
) -> int:
    """Run ``cmd`` (the background command) in its own process group and STOP that group while a timing job measures (gpuq ``--quiet`` job running), continuing it after.
    Background QoS is not quiet for a host-bound decode (D9: a cpu-heavy build swung Qwen3-Omni reps 61-90 tok/s while gpuq said quiet), so the command no longer runs beside
    a measurement at all. Only this wrapper's own child group is signalled; it always continues the group on any exit (and a dead wrapper's group is continued by ``holders``)."""
    base = base or root()
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    if rec is not None:
        with contextlib.suppress(OSError, ValueError):
            data = json.loads(rec.read_text())
            data["pgid"] = proc.pid
            rec.write_text(json.dumps(data))
    stopped_at: float | None = None
    paused_s, pauses = 0.0, 0
    started = time.time()

    def go() -> None:
        nonlocal stopped_at, paused_s
        if stopped_at is not None:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGCONT)
            paused_s += time.time() - stopped_at
            stopped_at = None

    try:
        while True:
            try:
                rc = proc.wait(timeout=poll_s)
                break
            except subprocess.TimeoutExpired:
                pass
            busy = measuring(base)
            if busy and stopped_at is None:
                with contextlib.suppress(OSError):
                    os.killpg(proc.pid, signal.SIGSTOP)
                stopped_at, pauses = time.time(), pauses + 1
                print(
                    f"cpu-heavy: stopped while the timing job {busy[0]['label']} measures (continues when it ends)",
                    file=sys.stderr,
                    flush=True,
                )
            elif not busy and stopped_at is not None:
                go()
                print("cpu-heavy: continued", file=sys.stderr, flush=True)
    except BaseException:
        go()
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGINT)
        proc.wait()
        raise
    finally:
        go()
    history_append(
        base,
        {
            "label": label,
            "cmd": cmd[:4],
            "start": started,
            "end": time.time(),
            "paused_s": round(paused_s, 1),
            "pauses": pauses,
            "rc": rc,
        },
    )
    return int(rc)


def register(base: Path, label: str, cmd: list[str]) -> Path:
    d = base / "cpu-heavy"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{os.getpid()}.json"
    f.write_text(
        json.dumps(
            {"pid": os.getpid(), "label": label, "cmd": cmd[:6], "started": time.time()}
        )
    )
    return f


def requested_pass(cmd: list[str]) -> str | None:
    """The ``PLAYWRIGHT_PASS`` the caller already chose: an ``env`` prefix in the command (``cpu-heavy -- env PLAYWRIGHT_PASS=timing npx playwright test``) or the inherited
    environment; None when it is unset. The wrapper owns the split, so a caller's value is honoured, never combined with the other pass."""
    for c in cmd:
        if c.startswith("PLAYWRIGHT_PASS="):
            return c.split("=", 1)[1]
    return os.environ.get("PLAYWRIGHT_PASS") or None


def is_playwright(cmd: list[str]) -> bool:
    return any(
        Path(c).name in {"playwright", "playwright.cmd", "browser-shards.mjs"}
        or c in {"test:browser", "test:browser:shards"}
        for c in cmd
    )


def run_timing_job(
    cmd: list[str], *, label: str, priority: int, timeout_min: float, gq=None
) -> int:
    """The timing pass as a gpuq job: quiet, 6 GB (four shards peak at 4.4), the caller's priority. Returns the job's exit status (1 when it never produced one); a queue that cannot be
    reached raises ``OSError``/``RuntimeError`` for the caller's strict-wait fallback."""
    if gq is None:
        from yunshu_verify.gpuq import Gpuq

        gq = Gpuq()
    jid = gq.submit(
        label,
        ["env", "PLAYWRIGHT_PASS=timing", *cmd],
        timeout_min=timeout_min,
        mem_gb=6,
        stall_min=15,
        priority=priority,
        quiet=True,
        cwd=Path.cwd(),
    )
    print(
        f"cpu-heavy: timing pass queued as {jid} (priority {priority}, quiet, timeout {timeout_min:g} min)",
        file=sys.stderr,
        flush=True,
    )
    job = gq.wait(jid)
    with contextlib.suppress(Exception):
        print(gq.log_text(job.id)[-2000:], file=sys.stderr)
    return int(job.rc) if job.rc is not None else 1


def main(argv: list[str] | None = None, *, sleep=time.sleep, run=None, gq=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--wait-for-measuring",
        action="store_true",
        help="also wait while a timing job runs (strict)",
    )
    ap.add_argument(
        "--priority",
        type=int,
        default=5,
        help="gpuq priority of the timing pass (default 5)",
    )
    ap.add_argument(
        "--timing-timeout-min",
        type=float,
        default=30.0,
        help="timeout of the timing-pass job (default 30)",
    )
    ap.add_argument(
        "--no-split",
        action="store_true",
        help="run a Playwright command as one background pass (no timing pass)",
    )
    ap.add_argument("--max-wait-min", type=float, default=240.0)
    ap.add_argument("--label", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        print("cpu-heavy: no command (put it after --)", file=sys.stderr)
        return 2
    base = root()
    background = BACKGROUND if shutil.which("taskpolicy") else ["nice", "-n", "10"]
    split = is_playwright(cmd) and not a.no_split
    chosen = requested_pass(cmd) if is_playwright(cmd) else None
    if chosen not in (None, "rest", "timing"):
        print(
            f"cpu-heavy: PLAYWRIGHT_PASS={chosen} is neither rest nor timing; leave it unset and cpu-heavy runs both passes",
            file=sys.stderr,
        )
        return 2
    rec = register(base, a.label or Path(cmd[0]).name, cmd)
    if (
        run is None
    ):  # the real run: the command is stopped while a timing job measures (an injected ``run`` is the tests')

        def run(c, env=None):
            return run_managed(
                c, env, base=base, rec=rec, label=a.label or Path(cmd[0]).name
            )

    try:
        if (
            chosen == "rest"
        ):  # the caller asked for the rest pass only: background QoS, no timing job
            return int(
                run([*background, *cmd], env={**os.environ, "PLAYWRIGHT_PASS": "rest"})
            )
        if (
            chosen == "timing"
        ):  # the caller asked for the timing pass only: it goes to the gpuq timing job, never to the background pass (a blank page renders 5-10 fps there)
            try:
                return run_timing_job(
                    list(cmd),
                    label=f"cpu-heavy-timing-{a.label or Path(cmd[0]).name}"[:60],
                    priority=a.priority,
                    timeout_min=a.timing_timeout_min,
                    gq=gq,
                )
            except (OSError, RuntimeError, ImportError) as exc:
                print(
                    f"cpu-heavy: gpuq unavailable ({exc}); waiting for a gap in the timing jobs",
                    file=sys.stderr,
                )
                if rc := wait_for_measuring(base, a.max_wait_min, sleep):
                    return rc
                return int(
                    run(list(cmd), env={**os.environ, "PLAYWRIGHT_PASS": "timing"})
                )
        if not split:
            if a.wait_for_measuring and (
                rc := wait_for_measuring(base, a.max_wait_min, sleep)
            ):
                return rc
            return int(run([*background, *cmd]))
        rc_rest = int(
            run([*background, *cmd], env={**os.environ, "PLAYWRIGHT_PASS": "rest"})
        )
        try:  # a gpuq job takes its turn between timing jobs; it never overlaps a measuring one
            rc_timing = run_timing_job(
                list(cmd),
                label=f"cpu-heavy-timing-{a.label or Path(cmd[0]).name}"[:60],
                priority=a.priority,
                timeout_min=a.timing_timeout_min,
                gq=gq,
            )
        except (
            OSError,
            RuntimeError,
            ImportError,
        ) as exc:  # no queue to ask: wait for a gap instead
            print(
                f"cpu-heavy: gpuq unavailable ({exc}); waiting for a gap in the timing jobs",
                file=sys.stderr,
            )
            if rc := wait_for_measuring(base, a.max_wait_min, sleep):
                return rc
            rc_timing = int(
                run(list(cmd), env={**os.environ, "PLAYWRIGHT_PASS": "timing"})
            )
        return rc_rest or rc_timing
    finally:
        rec.unlink(missing_ok=True)


def wait_for_measuring(base: Path, max_wait_min: float, sleep) -> int:
    """0 once no timing job is measuring; 75 after ``max_wait_min``."""
    t0, shown = time.time(), 0.0
    while True:
        busy = measuring(base)
        if not busy:
            return 0
        if time.time() - t0 > max_wait_min * 60:
            print(
                f"cpu-heavy: a timing job is still measuring after {max_wait_min:g} min ({busy[0]['label']}); not started",
                file=sys.stderr,
            )
            return 75
        if time.time() - shown >= 60:
            print(
                f"cpu-heavy: waiting for the timing job {busy[0]['label']} ({(time.time() - t0) / 60:.0f} min so far)",
                file=sys.stderr,
                flush=True,
            )
            shown = time.time()
        sleep(POLL_S)


if __name__ == "__main__":
    sys.exit(main())
