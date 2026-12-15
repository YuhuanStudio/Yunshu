"""Real-use check: serve a checkpoint the engine refuses and print the refusal as the server reports it.

python scripts/research/refusal_real_use.py MODEL_DIR PORT
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request


def _get(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except OSError as e:
        return 0, str(e)


def main() -> int:
    model, port = sys.argv[1], sys.argv[2]
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "yunshu_cli",
            "serve",
            "-m",
            model,
            "--port",
            port,
            "--no-console",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    out = ""
    try:
        for _ in range(120):
            time.sleep(1)
            code, body = _get(f"{base}/health/ready")
            if code and "reason" in body:
                break
        print("== /health/ready", code, body)
        print("== /v1/models", *_get(f"{base}/v1/models"))
    finally:
        proc.terminate()
        try:
            out = proc.communicate(timeout=30)[0]
        except subprocess.TimeoutExpired:
            proc.kill()
            out = proc.communicate()[0]
    print("== CLI output (refusal lines)")
    print(
        "\n".join(
            line
            for line in out.splitlines()
            if "diffusion" in line or "flat layout" in line or "FATAL" in line
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
