"""Serve one tiny checkpoint on a throwaway port and make one short chat call (SPEC-61 evidence; run under gpuq).

``tiny_serve_smoke.py MODEL_DIR PORT``. Exits nonzero unless the server comes up, answers 200 and returns a non-error
completion with at least one token. The server is killed with SIGKILL on every exit path. Never touches :8000.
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

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request


def check_port(port: int) -> int:
    if not 18990 <= port <= 18999:
        raise SystemExit(f"port {port} outside 18990-18999")
    return port


def completion_ok(body: dict) -> str | None:
    """None when the reply is a real completion, else why not."""
    choices = body.get("choices")
    if not choices:
        return "no choices"
    usage = body.get("usage") or {}
    if int(usage.get("completion_tokens", 0)) < 1:
        return "no completion tokens"
    msg = choices[0].get("message") or {}
    if not (
        msg.get("content") or msg.get("reasoning_content") or msg.get("tool_calls")
    ):
        return "empty message"
    return None


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    model, port = argv[0], check_port(int(argv[1]))
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "-m",
            model,
            "--host",
            "127.0.0.1",
            "-p",
            str(port),
        ],
        env=_hermetic.server_env(
            declared=dict(_hermetic.scrub()[0], YUNSHU_AUTH_DISABLED="1")
        ),
    )
    try:
        end = time.time() + 240
        while time.time() < end:
            if proc.poll() is not None:
                print(f"server exited rc={proc.returncode}", flush=True)
                return 3
            try:
                with urllib.request.urlopen(base + "/health", timeout=3) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(2)
        else:
            print("server did not come up", flush=True)
            return 4
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(
                {
                    "model": os.path.basename(model.rstrip("/")),
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "max_tokens": 8,
                    "temperature": 0,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=240) as r:
            body = json.loads(r.read())
        why = completion_ok(body)
        print(
            "RESULT",
            json.dumps({"ok": why is None, "why": why, "usage": body.get("usage")}),
            flush=True,
        )
        return 0 if why is None else 5
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
        proc.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
