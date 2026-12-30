"""Real check of the measured MTP-vs-plain choice: a server on MODEL with an isolated HOME (empty device_certs.json) must log the
calibration pair and its verdict while idle after the first load (which does not wait for it), and a second start must reuse
the remembered verdict without measuring.

    python scripts/research/invcost_calibrate_check.py MODEL --out OUT.json [--port 18992]
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import contextlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "qsa_rows_decline_served", Path(__file__).with_name("qsa_rows_decline_served.py")
)
served = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(served)


def start(
    model: str, port: int, home: str, log: Path, wait_for: str | None = None
) -> tuple[str, float]:
    tree = (
        Path(__file__).resolve().parents[2]
    )  # this checkout, not whichever tree the venv's editable install names
    env = dict(
        _hermetic.scrub()[0],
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
        env=_hermetic.server_env(declared=env),
        stdout=open(log, "w"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
        cwd=tree,
        start_new_session=True,
    )
    try:
        served.wait_up(
            proc, port, 1800
        )  # no request before the port is this server's own
        name = served.model_name(port)
        served.stream(port, name, [{"role": "user", "content": "Say hello."}], 8)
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
                "first_answer_s": t1,
                "second_answer_s": t2,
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
