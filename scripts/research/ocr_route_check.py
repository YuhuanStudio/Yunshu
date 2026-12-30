"""/v1/ocr on a real OCR checkpoint: the picture's words come back as text, with no think tags.

Usage: ocr_route_check.py MODEL_DIR."""

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

BASE = "http://127.0.0.1:18995"
BOUNDARY = "yunshu-ocr-check"


def form():
    from PIL import Image, ImageDraw

    out = io.BytesIO()
    picture = Image.new("RGB", (360, 80), "white")
    ImageDraw.Draw(picture).text((20, 20), "BANANA 42", fill="black", font_size=40)
    picture.save(out, "PNG")
    head = (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    )
    return head.encode() + out.getvalue() + f"\r\n--{BOUNDARY}--\r\n".encode()


def verdict(text):
    return "banana" in text.lower() and "<think" not in text and "</think" not in text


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
             "yunshu_gateway.main:app", "--host", "127.0.0.1", "--port", "18995"],
            env=_hermetic.server_env(declared=env), stdout=sink, stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        for _ in range(300):
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(BASE + "/v1/models", timeout=2) as r:
                    print(
                        "card:",
                        json.load(r)["data"][0].get("yunshu", {}).get("reasoning"),
                    )
                break
            except OSError:
                time.sleep(1)
        request = urllib.request.Request(
            BASE + "/v1/ocr",
            form(),
            {"content-type": f"multipart/form-data; boundary={BOUNDARY}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as r:
                got = json.load(r)
        except OSError as e:
            with open(log) as f:
                print(f"FAIL {e}\n{f.read()[-2000:]}")
            return 1
        ok = verdict(got["text"])
        print(f"{'PASS' if ok else 'FAIL'} ocr: {got['text'][:80]!r}")
        return 0 if ok else 1
    finally:
        server.kill()
        server.wait()


if __name__ == "__main__":
    sys.exit(main())
