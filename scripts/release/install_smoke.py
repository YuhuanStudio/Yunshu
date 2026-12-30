"""Serve a tiny model from an INSTALLED yunshu and check one completion; fail closed, always kill the server.

    gpuq submit --label pkg-smoke -- python scripts/release/install_smoke.py --yunshu BIN --model DIR --home DIR --port 18990

``--home`` isolates ~/.yunshu. The command exits nonzero on any missing evidence (no ready server, no text,
an empty or non-200 reply)."""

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
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


def completion_text(body: dict) -> str:
    """The assistant text of a chat completion; raises ValueError when there is none."""
    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"no choices in reply: {str(body)[:200]}") from e
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"empty completion: {str(body)[:200]}")
    return text


def post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status != 200:
            raise ValueError(f"HTTP {r.status}")
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yunshu", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--port", type=int, default=18990)
    ap.add_argument("--ready-seconds", type=float, default=240)
    a = ap.parse_args()
    if not 18990 <= a.port <= 18999:
        print("port must be in 18990-18999")
        return 2
    env = dict(_hermetic.scrub()[0], HOME=a.home)
    proc = subprocess.Popen(
        [a.yunshu, "serve", "-m", a.model, "--port", str(a.port)],
        env=_hermetic.server_env(declared=env),
        stdout=sys.stdout,
        stderr=sys.stderr,
        start_new_session=True,
    )
    base = f"http://127.0.0.1:{a.port}"
    try:
        deadline = time.time() + a.ready_seconds
        while True:
            if proc.poll() is not None:
                print(f"FAIL: server exited rc={proc.returncode} before ready")
                return 1
            try:
                urllib.request.urlopen(f"{base}/v1/models", timeout=3).read()
                break
            except (urllib.error.URLError, OSError):
                if time.time() > deadline:
                    print("FAIL: server not ready in time")
                    return 1
                time.sleep(2)
        body = post(
            f"{base}/v1/chat/completions",
            {
                "model": a.model,
                "messages": [
                    {"role": "user", "content": "What is 2+2? Answer briefly."}
                ],
                "max_tokens": 24,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            120,
        )
        print("REPLY:", repr(completion_text(body)))
        print("PASS")
        return 0
    except (ValueError, urllib.error.URLError, OSError) as e:
        print(f"FAIL: {e}")
        return 1
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


if __name__ == "__main__":
    sys.exit(main())
