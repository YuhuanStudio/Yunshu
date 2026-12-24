"""Real check of the measured MTP-vs-plain choice: a server on MODEL with an isolated HOME (empty device_certs.json) must log the
calibration pair and its verdict while idle after the first load (which does not wait for it), and a second start must reuse
the remembered verdict without measuring.

    python scripts/research/invcost_calibrate_check.py MODEL --out OUT.json [--port 18992]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def start(
    model: str, port: int, home: str, log: Path, wait_for: str | None = None
) -> tuple[str, float]:
    tree = (
        Path(__file__).resolve().parents[2]
    )  # this checkout, not whichever tree the venv's editable install names
    env = dict(
        os.environ,
        HOME=home,
        PYTHONPATH=str(tree / "python"),
        YUNSHU_HOST="127.0.0.1",
        YUNSHU_CONSOLE="0",
    )
    env.pop("YUNSHU_DRAFT", None)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "--model",
            model,
            "--port",
            str(port),
            "--no-console",
        ],
        env=env,
        stdout=open(log, "w"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
        cwd=tree,
        start_new_session=True,
    )
    try:
        for _ in range(1800):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError("server exited") from None
                time.sleep(1)
        else:
            raise RuntimeError("server not ready")
        ready = time.monotonic() - t0
        while wait_for and wait_for not in log.read_text(errors="replace"):
            if proc.poll() is not None or time.monotonic() - t0 > ready + 600:
                raise RuntimeError(f"no {wait_for!r} in {log}")
            time.sleep(2)
        return log.read_text(errors="replace"), ready
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, 9)
        proc.wait(30)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18992)
    a = ap.parse_args()
    if not 18990 <= a.port <= 18998:
        return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as home:
        first, t1 = start(
            a.model,
            a.port,
            home,
            out.with_suffix(".first.log"),
            "spec calibration:",
        )
        second, t2 = start(a.model, a.port, home, out.with_suffix(".second.log"))
        stored = (Path(home) / ".yunshu/cache/device_certs.json").read_text()
    pick = [
        ln
        for ln in first.splitlines()
        if "spec calibration" in ln or "Speculative decoding" in ln
    ]
    again = [
        ln
        for ln in second.splitlines()
        if "spec calibration" in ln or "Speculative decoding" in ln
    ]
    ok = any("spec calibration:" in ln for ln in pick) and not any(
        "spec calibration:" in ln for ln in again
    )
    out.write_text(
        json.dumps(
            {
                "first_s": t1,
                "second_s": t2,
                "first": pick,
                "second": again,
                "stored": json.loads(stored),
                "ok": ok,
            },
            indent=1,
        )
    )
    print("OK" if ok else "FAIL", pick, again)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
