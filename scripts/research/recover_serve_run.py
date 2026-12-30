"""Serve a model in an isolated HOME, run one client against it, stop the server (RECOVER probes).

    recover_serve_run.py --model DIR --tag T [--port 18991] -- client.py --url {url} --model {model} --out {out}

Placeholders in the client argv: {url} {model} {out} {home}. The server inherits this process's environment (YUNSHU_*
knobs, YUNSHU_RECOVER_CONSTS + PYTHONPATH for constant overrides). When YUNSHU_RECOVER_CONSTS is set, every override
must appear as an ``applied`` line in the server log, else the run fails. Prints ``RECOVER_SERVE ...``.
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
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

BASE = host.BUILD_ROOT / "recover"


def expand(argv: list[str], mapping: dict[str, str]) -> list[str]:
    out = []
    for a in argv:
        for k, v in mapping.items():
            a = a.replace("{" + k + "}", v)
        out.append(a)
    return out


def missing_overrides(spec: str, log_text: str) -> list[str]:
    """Overrides in ``spec`` (NAME=value;...) with no 'RECOVER_CONSTS applied NAME=value' line in the server log."""
    miss = []
    for item in filter(None, (s.strip() for s in spec.split(";"))):
        target, _, raw = item.partition("=")
        if f"RECOVER_CONSTS applied {target}=" not in log_text:
            miss.append(target)
    return miss


def wait_ready(url: str, proc: subprocess.Popen, seconds: int = 900) -> None:
    for _ in range(seconds // 2):
        if proc.poll() is not None:
            raise SystemExit(f"server exited rc={proc.returncode}")
        try:
            urllib.request.urlopen(url + "/health", timeout=2)
            return
        except Exception:  # noqa: BLE001
            time.sleep(2)
    raise SystemExit("server did not become ready")


def main() -> int:
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=18991)
    a = ap.parse_args(argv[:cut])
    client = argv[cut + 1 :]
    if not client:
        raise SystemExit("no client command after --")
    home = BASE / a.tag
    shutil.rmtree(home, ignore_errors=True)
    (home / "tmp").mkdir(parents=True)
    log = home / "server.log"
    hf = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    env = dict(
        _hermetic.scrub()[0],
        HOME=str(home),
        YUNSHU_HOME=str(home / ".yunshu"),
        TMPDIR=str(home / "tmp"),
        HF_HOME=hf,
        HF_HUB_OFFLINE="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_CONSOLE="0",
        YUNSHU_OBSERVE="1",
    )
    url = f"http://127.0.0.1:{a.port}"
    srv = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "-m",
            a.model,
            "--port",
            str(a.port),
        ],
        env=_hermetic.server_env(declared=env),
        stdout=log.open("wb"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        wait_ready(url, srv)
        mid = json.load(urllib.request.urlopen(url + "/v1/models", timeout=30))["data"][
            0
        ]["id"]
        cmd = expand(
            client,
            {
                "url": url,
                "model": mid,
                "out": str(home / "out.jsonl"),
                "home": str(home),
            },
        )
        rc = subprocess.call(cmd, env=env)
        spec = os.environ.get("YUNSHU_RECOVER_CONSTS", "")
        miss = missing_overrides(spec, log.read_text(errors="replace")) if spec else []
        print(
            "RECOVER_SERVE",
            json.dumps(
                {
                    "client_rc": rc,
                    "server_alive": srv.poll() is None,
                    "overrides_missing": miss,
                    "consts": spec,
                }
            ),
            flush=True,
        )
        return 1 if (rc or miss or srv.poll() is not None) else 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(srv.pid, signal.SIGKILL)


if __name__ == "__main__":
    raise SystemExit(main())
