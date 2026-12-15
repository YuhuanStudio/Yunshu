"""Wait for the multi-model engine of multimodel_console_job.sh, then capture every console page against it.

    python scripts/research/multimodel_shots_when_up.py --tree TREE --out DIR --tag before [--engine URL]

CPU only (a console process and a headless browser). Waits until the engine answers and every model of the job has
served a request (so each page has data to show), starts the console process from TREE on its own port, runs
frontend/scripts/multimodel-shots.mjs with a few extra seconds between captures, then stops the console process.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PY = sys.executable


def get(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--engine", default="http://127.0.0.1:18990")
    ap.add_argument("--console-port", type=int, default=18997)
    ap.add_argument("--wait-hours", type=float, default=8.0)
    ap.add_argument("--want-models", type=int, default=6)
    ap.add_argument("--warm-s", type=float, default=240.0)
    ap.add_argument(
        "--load-wait-s",
        type=float,
        default=900.0,
        help="how long every model may take to load",
    )
    a = ap.parse_args()
    tree, out = Path(a.tree), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.wait_hours * 3600
    beat = 0.0

    def progress(msg: str) -> None:
        """One line per minute at most: gpuq kills a job silent for 10 minutes."""
        nonlocal beat
        if time.time() - beat >= 60:
            beat = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    while True:  # one long wait: the engine job sits in the gpuq queue
        try:
            if get(f"{a.engine}/health", 3).get("status"):
                break
        except Exception:  # noqa: BLE001 - not up yet
            pass
        if time.time() > deadline:
            print("FAIL engine never came up", flush=True)
            return 1
        progress("waiting for the engine")
        time.sleep(10)
    print("engine up", flush=True)
    t0 = time.time()
    loaded = 0
    while (
        time.time() - t0 < a.load_wait_s
    ):  # every model loaded by the load driver, then some traffic
        try:
            st = get(f"{a.engine}/v1/yunshu/status")
            loaded = sum(1 for m in st["models"] if m.get("loaded"))
            if loaded >= a.want_models and time.time() - t0 > a.warm_s:
                break
        except Exception:  # noqa: BLE001
            pass
        progress(f"{loaded}/{a.want_models} models loaded, {time.time() - t0:.0f}s")
        time.sleep(min(10.0, max(0.05, a.load_wait_s / 20)))
    if (
        loaded < a.want_models
    ):  # fail closed: screenshots of a half-loaded engine are not evidence
        print(
            f"FAIL only {loaded}/{a.want_models} models loaded after {time.time() - t0:.0f}s",
            flush=True,
        )
        return 1
    home = Path(a.out).parent / ("console-home-" + a.tag)
    home.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": str(tree / "python"),
        "YUNSHU_CONSOLE_DB": str(home / "history.sqlite"),
        "YUNSHU_CONSOLE_PORT": str(a.console_port),
        "PLAYWRIGHT_BROWSERS_PATH": os.environ.get("PLAYWRIGHT_BROWSERS_PATH", ""),
    }
    console = subprocess.Popen(
        [
            PY,
            "-m",
            "yunshu_cli",
            "console",
            "--engine",
            a.engine,
            "--port",
            str(a.console_port),
        ],
        cwd=tree,
        env=env,
        stdout=open(out / f"console-{a.tag}.log", "wb"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        base = f"http://127.0.0.1:{a.console_port}"
        for _ in range(60):
            try:
                if get(f"{base}/v1/yunshu/console", 3).get("up"):
                    break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        else:
            print("FAIL console never up", flush=True)
            return 1
        print("console up; history fills for 90 s", flush=True)
        time.sleep(90)  # the console's own history fills while the load runs
        # Stream the capture script's lines (one per page) so the queue sees progress; kill it at 25 minutes.
        shots = subprocess.Popen(
            [
                "node",
                "scripts/multimodel-shots.mjs",
                "--base",
                base,
                "--out",
                str(out),
                "--tag",
                a.tag,
            ],
            cwd=tree / "frontend",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        killer = threading.Timer(1500, lambda: os.killpg(shots.pid, signal.SIGKILL))
        killer.start()
        lines: list[str] = []
        assert shots.stdout is not None
        for line in shots.stdout:
            lines.append(line)
            print("shots:", line.rstrip(), flush=True)
        rc = shots.wait()
        killer.cancel()
        (out / f"shots-{a.tag}.log").write_text("".join(lines))
        shot_pages = sum(1 for ln in lines if "empty/unknown lines" in ln)
        if (
            rc == 0 and shot_pages < 15
        ):  # every route + overview-settled + two mobile views is 18 lines
            print(f"FAIL only {shot_pages} page captures reported", flush=True)
            return 1
        print("complete: true" if rc == 0 else f"FAIL shots rc={rc}", flush=True)
        return rc
    finally:
        try:
            os.killpg(console.pid, signal.SIGTERM)
        except Exception:  # noqa: BLE001
            console.terminate()


if __name__ == "__main__":
    sys.exit(main())
