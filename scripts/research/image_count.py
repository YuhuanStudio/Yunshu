"""count_tokens against the real prompt tokens of one picture request, three sizes, on a real model.

Usage: image_count.py MODEL_DIR. Exit 1 when the server fails or an estimate is off by over 5 %."""

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

from PIL import Image

BASE = "http://127.0.0.1:18992"
SIZES = ((224, 224), (640, 480), (1600, 1200))


def body(model, size):
    out = io.BytesIO()
    Image.new("RGB", size, (90, 120, 200)).save(out, "PNG")
    source = {
        "type": "base64",
        "media_type": "image/png",
        "data": base64.b64encode(out.getvalue()).decode(),
    }
    content = [
        {"type": "image", "source": source},
        {"type": "text", "text": "Describe."},
    ]
    return {"model": model, "messages": [{"role": "user", "content": content}]}


def total(usage):
    keys = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    return sum(usage.get(k) or 0 for k in keys)


def post(path, payload):
    req = urllib.request.Request(
        BASE + path, json.dumps(payload).encode(), {"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def main():
    home = tempfile.mkdtemp()
    log = os.path.join(home, "server.log")
    env = {
        **_hermetic.scrub()[0],
        "YUNSHU_MODEL": sys.argv[1],
        "PYTHONPATH": "python",
        "HOME": home,
    }
    with open(log, "w") as sink:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "--app-dir", "python",
             "yunshu_gateway.main:app", "--host", "127.0.0.1", "--port", "18992"],
            env=_hermetic.server_env(declared=env), stdout=sink, stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        for _ in range(300):
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(BASE + "/v1/models", timeout=2) as r:
                    name = json.load(r)["data"][0]["id"]
                break
            except OSError:
                time.sleep(1)
        else:
            name = None
        if server.poll() is not None:
            with open(log) as f:
                print(f.read()[-3000:])
            return 1
        worst = 0.0
        for size in SIZES:
            payload = body(name, size)
            estimate = post("/v1/messages/count_tokens", payload)["input_tokens"]
            real = total(post("/v1/messages", {**payload, "max_tokens": 1})["usage"])
            off = (estimate - real) / real
            worst = max(worst, abs(off))
            print(f"{size}: count_tokens {estimate}, prompt {real}, off {off:+.1%}")
        return 0 if worst <= 0.05 else 1
    finally:
        server.kill()


if __name__ == "__main__":
    sys.exit(main())
