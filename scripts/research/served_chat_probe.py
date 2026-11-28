"""Start `yunshu serve` on a model, post chat bodies from a JSON list, print each full reply as one JSON line, kill -9 the server.

Runs INSIDE a gpuq job:  served_chat_probe.py MODEL BODIES.json [--port 18993]
Each body gets `model` filled in. Exits nonzero if the server never comes up or any request fails.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

BIN = f"{host.MAIN_CHECKOUT}/.venv/bin/yunshu"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("bodies")
    ap.add_argument("--port", type=int, default=18993)
    ap.add_argument("--ready-s", type=float, default=900)
    a = ap.parse_args(argv)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    env.update(
        HF_HUB_OFFLINE="1",
        NO_PROXY="127.0.0.1",
        PYTHONPATH=str(Path(__file__).resolve().parents[2] / "python"),
    )
    proc = subprocess.Popen(
        [BIN, "serve", "-m", a.model, "--port", str(a.port)],
        env=env,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{a.port}"
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None or time.time() - t0 > a.ready_s:
                print("server not ready", file=sys.stderr)
                return 2
            try:
                with urllib.request.urlopen(url + "/v1/models", timeout=3) as r:
                    mid = json.load(r)["data"][0]["id"]
                break
            except Exception:
                time.sleep(2)
        for body in json.loads(Path(a.bodies).read_text()):
            body["model"] = mid
            path = body.pop("_path", "/v1/chat/completions")
            r = urllib.request.Request(
                url + path,
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(r, timeout=600) as resp:
                print(json.dumps(json.load(resp), ensure_ascii=False), flush=True)
        return 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
