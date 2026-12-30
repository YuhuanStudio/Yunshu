"""Throwaway engine plus two console processes for the icon before/after screenshots (SPEC-53).

Runs under gpuq. Starts one engine (models dir read-only, isolated HOME) and one console per build
(`--before-static` serves main's build, `--after-static` this tree's), prints their ports, then
waits for the stop file and kills what it started. Never touches :8000.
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
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PORT_LO, PORT_HI = 18990, 18999


def check_ports(ports: list[int]) -> None:
    for port in ports:
        if not PORT_LO <= port <= PORT_HI:
            raise SystemExit(f"port {port} outside {PORT_LO}-{PORT_HI}")
    if len(set(ports)) != len(ports):
        raise SystemExit("ports must differ")


def wait_http(url: str, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--engine-port", type=int, default=18991)
    ap.add_argument("--before-port", type=int, default=18992)
    ap.add_argument("--after-port", type=int, default=18993)
    ap.add_argument("--before-static", required=True)
    ap.add_argument("--after-static", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument(
        "--ctl-dir",
        required=True,
        help="existing directory; creating a file named stop in it ends the run",
    )
    ap.add_argument("--max-seconds", type=float, default=900)
    a = ap.parse_args()
    check_ports([a.engine_port, a.before_port, a.after_port])
    for p in (a.before_static, a.after_static):
        if not (Path(p) / "index.html").is_file():
            raise SystemExit(f"no console build at {p}")
    stop = Path(a.ctl_dir) / "stop"
    stop.unlink(missing_ok=True)
    env = dict(_hermetic.scrub()[0], HOME=a.home, YUNSHU_AUTH_DISABLED="1")
    py = sys.executable
    engine = f"http://127.0.0.1:{a.engine_port}"
    procs: list[subprocess.Popen] = []

    def spawn(cmd: list[str]) -> subprocess.Popen:
        p = subprocess.Popen(
            cmd, env=_hermetic.server_env(declared=env), start_new_session=False
        )
        procs.append(p)
        return p

    rc = 1
    try:
        spawn(
            [
                py,
                "-m",
                "yunshu_cli",
                "serve",
                "-d",
                a.models_dir,
                "-p",
                str(a.engine_port),
            ]
        )
        if not wait_http(engine + "/health", 180):
            print("engine did not come up", flush=True)
            return 2
        for port, static in (
            (a.before_port, a.before_static),
            (a.after_port, a.after_static),
        ):
            spawn(
                [
                    py,
                    "-m",
                    "yunshu_console",
                    "--engine",
                    engine,
                    "--port",
                    str(port),
                    "--no-history",
                    "--static-dir",
                    static,
                ]
            )
            if not wait_http(f"http://127.0.0.1:{port}/", 60):
                print(f"console {port} did not come up", flush=True)
                return 3
        print(
            f"READY engine={a.engine_port} before={a.before_port} after={a.after_port}",
            flush=True,
        )
        end = time.time() + a.max_seconds
        while time.time() < end and not stop.exists():
            for p in procs:
                if p.poll() is not None:
                    print(f"child {p.args[2:4]} exited rc={p.returncode}", flush=True)
                    return 4
            time.sleep(2)
        rc = 0
    finally:
        for p in procs:
            if p.poll() is None:
                os.kill(p.pid, signal.SIGKILL)
        for p in procs:
            p.wait()
        print("stopped", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
