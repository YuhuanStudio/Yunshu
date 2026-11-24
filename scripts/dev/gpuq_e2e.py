#!/usr/bin/env python3
"""End-to-end check of the GPU queue daemon on a scratch queue directory (never the live one).

    python scripts/dev/gpuq_e2e.py --dir /Volumes/P5Plus/yunshu-build/gpuq-e2e-1

Starts a real daemon (the way ``gpuq submit`` does) against $GPUQ_DIR=<dir> with short knobs and drives it through the
CLI with sleeping jobs, p-1 to p5: priority order, priority preemption (SIGSTOP / SIGCONT of a p-1 job), the serving
pause, line holding, a --quiet job and the idle admission of a p<0 backlog job. Exit 0 when every scenario passes.
The daemon is stopped through the pid in <dir>/daemon.lock at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

DEV = Path(__file__).resolve().parent
GPUQ = DEV / "gpuq.py"
JOB = "import sys,time\ntime.sleep(float(sys.argv[1]))\n"
RESULTS: list[tuple[str, bool, str]] = []


class Q:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.env = dict(
            os.environ,
            GPUQ_DIR=str(root),
            GPUQ_BACKLOG_GRACE_S="60",
            GPUQ_BACKLOG_ACTIVE_S="0",
            GPUQ_HOLD_GAP_S="8",
            GPUQ_IDLE_ADMIT_S="6",
            GPUQ_QUIET_HOLD_MAX_S="30",
        )

    def cli(self, *args: str, owner: str | None = None) -> str:
        env = dict(self.env)
        if owner:
            env["GPUQ_OWNER"] = owner
        r = subprocess.run(
            [sys.executable, str(GPUQ), *args], env=env, capture_output=True, text=True
        )
        if r.returncode:
            raise RuntimeError(f"gpuq {' '.join(args)}: {r.stderr or r.stdout}")
        return r.stdout.strip()

    def submit(
        self, label: str, priority: int, seconds: float, owner: str, *extra: str
    ) -> str:
        return self.cli(
            "submit", "--label", label, "--priority", str(priority), "--mem-gb", "0.5",
            *extra, "--", sys.executable, "-c", JOB, str(seconds), owner=owner,
        ).splitlines()[-1]  # fmt: skip

    def job(self, jid: str) -> dict:
        try:
            return json.loads((self.root / "jobs" / f"{jid}.json").read_text())
        except (OSError, ValueError):
            return {}

    def wait(self, jids: list[str], timeout: float = 120.0) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if all(
                self.job(j).get("state")
                in ("done", "failed", "timeout", "cancelled", "lost")
                for j in jids
            ):
                return
            time.sleep(0.25)
        raise TimeoutError(
            f"jobs unfinished: {[(j, self.job(j).get('state')) for j in jids]}"
        )

    def until(self, what: str, cond, timeout: float = 60.0) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return
            time.sleep(0.1)
        raise TimeoutError(what)

    def stop_daemon(self) -> None:
        try:
            pid = int((self.root / "daemon.lock").read_text().strip())
            os.kill(pid, signal.SIGTERM)
        except (OSError, ValueError):
            pass


def scenario(name):
    def deco(fn):
        def run(q: Q) -> None:
            try:
                note = fn(q) or ""
                RESULTS.append((name, True, note))
            except BaseException as exc:  # noqa: BLE001 - every scenario reports
                RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
            print(
                f"{'PASS' if RESULTS[-1][1] else 'FAIL'} {name} {RESULTS[-1][2]}",
                flush=True,
            )

        run.__name__ = fn.__name__
        return run

    return deco


@scenario("priority order p5 > p3 > p1 > p-1")
def order(q: Q) -> str:
    blk = q.submit("ord-blk", 0, 3, "blk")
    q.until("blocker running", lambda: q.job(blk).get("state") == "running")
    ids = {p: q.submit(f"ord-p{p}", p, 1, f"o{p}") for p in (-1, 1, 3, 5)}
    q.wait([blk, *ids.values()])
    started = sorted(ids, key=lambda p: q.job(ids[p])["started"])
    assert started == [5, 3, 1, -1], f"start order {started}"
    return f"order {started}"


@scenario(
    "p1 preempts a running p-1 (pause when memory admits both, else requeue); p-1 then finishes"
)
def preempt(q: Q) -> str:
    low = q.submit("pre-low", -1, 14, "low")
    q.until("p-1 running", lambda: q.job(low).get("state") == "running", 30)
    time.sleep(1)
    hi = q.submit("pre-hi", 1, 3, "hi")
    q.until(
        "p-1 paused or requeued",
        lambda: (
            q.job(low).get("paused") is True or q.job(low).get("state") == "cancelled"
        ),
        30,
    )
    how = "paused" if q.job(low).get("paused") else "requeued"
    q.wait([hi])
    if how == "paused":
        q.until("p-1 resumed", lambda: q.job(low).get("paused") is False, 30)
        q.wait([low])
        j = q.job(low)
        assert j["state"] == "done" and j["pauses"][0][1] is not None, j.get("pauses")
        end = j["ended"]
    else:  # the requeue is a new job with the same label: it must run after the p1 job and finish
        copies = [p for p in (q.root / "jobs").glob("*-pre-low.json") if p.stem != low]
        assert copies, "requeued copy missing"
        copy = copies[0].stem
        q.wait([copy])
        assert q.job(copy)["state"] == "done"
        end = q.job(copy)["ended"]
    assert q.job(hi)["ended"] <= end
    return how


@scenario("serving activity pauses a running job and releases it after idle_resume_s")
def serving_pause(q: Q) -> str:
    act = q.root / "activity.json"
    act.write_text(json.dumps({"schema": 1, "active": 0}))
    (q.root / "serving.json").write_text(
        json.dumps(
            {
                "activity_files": [str(act)],
                "poll_s": 0.2,
                "idle_start_s": 1,
                "idle_resume_s": 1,
                "reserve_gb": 0.5,
            }
        )  # fmt: skip
    )
    jid = q.submit("srv-job", 0, 12, "srv")
    q.until(
        "job running after idle_start_s",
        lambda: q.job(jid).get("state") == "running",
        30,
    )
    act.write_text(json.dumps({"schema": 1, "active": 1}))
    q.until("job paused", lambda: q.job(jid).get("paused") is True, 20)
    act.write_text(json.dumps({"schema": 1, "active": 0}))
    q.until("job resumed", lambda: q.job(jid).get("paused") is False, 20)
    q.wait([jid])
    (q.root / "serving.json").unlink()
    assert q.job(jid)["state"] == "done"
    return "paused and resumed"


@scenario("line holding: the running line keeps the lane for its next long job")
def hold(q: Q) -> str:
    a1 = q.submit("hold-a1", 0, 3, "lineA", "--timeout", "30")
    q.until("a1 running", lambda: q.job(a1).get("state") == "running")
    b1 = q.submit("hold-b1", 0, 1, "lineB", "--timeout", "30")
    a2 = q.submit("hold-a2", 0, 1, "lineA", "--timeout", "30")
    q.wait([a1, b1, a2])
    assert q.job(a2)["started"] < q.job(b1)["started"], (
        "line B ran before line A's next job"
    )
    return "a2 before b1"


@scenario("--quiet job waits its quiet window, then runs uncontended")
def quiet(q: Q) -> str:
    jid = q.submit(
        "quiet-job", 0, 1, "quiet", "--quiet", "--cpu-threshold", "100000",
        "--quiet-window", "2", "--quiet-max-wait", "30",
    )  # fmt: skip
    q.wait([jid])
    j = q.job(jid)
    assert j["state"] == "done", j["state"]
    waited = j["started"] - j["submitted"]
    assert waited >= 2.0, f"started after {waited:.1f}s, before the 2 s window"
    return f"waited {waited:.1f}s"


@scenario(
    "idle admission: a p-1 backlog job runs once the lane has been idle IDLE_ADMIT_S, not after the 60 s grace"
)
def idle_admit(q: Q) -> str:
    assert "IDLE_ADMIT_S" in (DEV / "gpuq_policy.py").read_text(), (
        "idle admission missing from this tree"
    )
    time.sleep(1)
    jid = q.submit("idle-p-1", -1, 1, "idlebk")
    t0 = time.time()
    q.wait([jid], 90)
    waited = q.job(jid)["started"] - t0
    # the lane was idle since the previous scenario ended; the 60 s grace alone would hold the job, the 6 s idle bypass admits it
    assert waited < 45, f"waited {waited:.1f}s: the grace held an idle lane"
    return f"started after {waited:.1f}s"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir",
        required=True,
        help="scratch queue directory (created; use an external disk)",
    )
    a = ap.parse_args()
    root = Path(a.dir)
    root.mkdir(parents=True, exist_ok=True)
    q = Q(root)
    try:
        for fn in (order, preempt, serving_pause, hold, quiet, idle_admit):
            fn(q)
    finally:
        q.stop_daemon()
    bad = [n for n, ok, _ in RESULTS if not ok]
    print(f"{len(RESULTS) - len(bad)}/{len(RESULTS)} scenarios passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
