"""SPEC-52 Flash-Next speed floor (gpuq job): the gate's record/replay pair on one checkpoint, one model resident.

  s52_flashnext.py --model DIR --out DIR [--port 18992] [--stock-port 18993]

1. stock mlx-vlm alone (check_stock_speed --record)
2. Yunshu alone, isolated HOME (check_stock_speed --replay against that record); the server is killed on exit.
Exit code = the replay's (0 PASS, 1 FAIL, 2 could not measure, 3 contended).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECK = ROOT / "scripts/release/check_stock_speed.py"


def check_cmd(
    python: str, model: str, url: str, out: Path, mode: str, stock_port: int
) -> list[str]:
    rec = out / "stock-rec.json"
    cmd = [python, str(CHECK), "--url", url, "--model", model, "--served-name", "x"]
    cmd += ["--stock-port", str(stock_port), "--stock-log", str(out / "stock.log")]
    cmd += [f"--{mode}", str(rec), "--output", str(out / f"{mode}.json")]
    return cmd


def server_env(out: Path, base: dict[str, str]) -> dict[str, str]:
    home = out / "home"
    return {
        **base,
        "HOME": str(home),
        "HF_HOME": str(home / "hf"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": str(ROOT / "python"),
    }


def served_name(url: str) -> str:
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


def wait_ready(url: str, proc: subprocess.Popen, timeout: float = 900.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/health/ready", timeout=2) as r:
                if json.load(r).get("ready") is True:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("server not ready")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--stock-port", type=int, default=18993)
    a = ap.parse_args(argv)
    out = a.out.resolve()
    (out / "home").mkdir(parents=True, exist_ok=True)
    (out / "stock-rec.json").unlink(missing_ok=True)
    url = f"http://127.0.0.1:{a.port}"
    rec = subprocess.run(
        check_cmd(sys.executable, a.model, url, out, "record", a.stock_port),
        cwd=ROOT,
    )
    if rec.returncode != 0 or not (out / "stock-rec.json").is_file():
        print(f"stock record failed rc={rec.returncode}", file=sys.stderr)
        return 2
    try:
        served_name(url)
    except OSError:
        pass
    else:
        print(f"port {a.port} already answers", file=sys.stderr)
        return 2
    log = (out / "yunshu.log").open("wb")
    proc = subprocess.Popen(
        [sys.executable, "-m", "yunshu_cli", "serve", "-m", a.model, "-p", str(a.port)],
        env=server_env(out, dict(os.environ)),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        wait_ready(url, proc)
        cmd = check_cmd(sys.executable, a.model, url, out, "replay", a.stock_port)
        cmd[cmd.index("--served-name") + 1] = served_name(url)
        return subprocess.run(cmd, cwd=ROOT).returncode
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
