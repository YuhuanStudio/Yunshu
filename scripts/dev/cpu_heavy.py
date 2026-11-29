#!/usr/bin/env python3
"""Run a CPU-heavy command (a Playwright full suite, a vite build, a local test fan-out) so that it cannot hold the GPU idle or disturb a timing job.

    scripts/dev/cpu-heavy [--label NAME] [--wait-for-measuring] [--max-wait-min N] -- COMMAND ARGS...

The command runs at macOS background QoS (``taskpolicy -b``: efficiency cores, throttled I/O) and nice 10. gpuq's CPU sampler does not count a process
niced to 10 or more as foreign load, so a frontend suite neither delays the admission of a timing job (the first version HELD timing jobs for a live holder:
the M5 sat idle with ten p5 jobs queued) nor trips its contention bound. The holder record in ``$GPUQ_DIR/cpu-heavy`` is kept for attribution only.
``--wait-for-measuring`` additionally waits while a timing job runs (the strict mode; exit 75 after ``--max-wait-min``).

Exit status: COMMAND's own.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

POLL_S = 15.0
BACKGROUND = ["nice", "-n", "10", "taskpolicy", "-b"]  # E-cores + throttled I/O + nice 10: invisible to gpuq's foreign-CPU sampler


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
        if d.get("state") == "running" and d.get("quiet") and d.get("device", "m5") in ("m5", "any") and _alive(d.get("pid")):
            out.append({"id": d.get("id"), "label": d.get("label"), "started": d.get("started")})
    return out


def register(base: Path, label: str, cmd: list[str]) -> Path:
    d = base / "cpu-heavy"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{os.getpid()}.json"
    f.write_text(json.dumps({"pid": os.getpid(), "label": label, "cmd": cmd[:6], "started": time.time()}))
    return f


def main(argv: list[str] | None = None, *, sleep=time.sleep, run=subprocess.call) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wait-for-measuring", action="store_true", help="also wait while a timing job runs (strict)")
    ap.add_argument("--max-wait-min", type=float, default=240.0)
    ap.add_argument("--label", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        print("cpu-heavy: no command (put it after --)", file=sys.stderr)
        return 2
    base = root()
    t0 = time.time()
    shown = 0.0
    while a.wait_for_measuring:
        busy = measuring(base)
        if not busy:
            break
        if time.time() - t0 > a.max_wait_min * 60:
            print(f"cpu-heavy: a timing job is still measuring after {a.max_wait_min:g} min ({busy[0]['label']}); not started", file=sys.stderr)
            return 75
        if time.time() - shown >= 60:
            print(f"cpu-heavy: waiting for the timing job {busy[0]['label']} ({(time.time() - t0) / 60:.0f} min so far)", file=sys.stderr, flush=True)
            shown = time.time()
        sleep(POLL_S)
    rec = register(base, a.label or Path(cmd[0]).name, cmd)
    try:
        return int(run([*(BACKGROUND if shutil.which("taskpolicy") else ["nice", "-n", "10"]), *cmd]))
    finally:
        rec.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
