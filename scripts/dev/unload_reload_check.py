#!/usr/bin/env python3
"""Load -> unload -> reload on a real server: greedy output must be identical across cycles.

    unload_reload_check.py --model DIR [--port 18996] [--cycles 2]

Run through gpuq. Model-manager mode serves the model from a temp models dir; /v1/models/unload drops it
(the last resident model, so the install registry restores every upstream patch) and the next chat reloads it.
Exit 0 only when every cycle's text equals the first and the server stayed healthy.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def call(port, path, body=None, method="POST"):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode() if body is not None else None,
        {"Content-Type": "application/json"},
        method=method,
    )
    return json.loads(urllib.request.urlopen(req, timeout=600).read() or b"{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18996)
    ap.add_argument("--cycles", type=int, default=2)
    a = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]
    name = pathlib.Path(a.model).name
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        os.symlink(a.model, pathlib.Path(d) / name)
        env = dict(os.environ, PYTHONPATH=str(root / "python"), YUNSHU_MULTI_MODEL="1", YUNSHU_MODELS_DIR=d)
        p = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "--app-dir", str(root / "python"), "yunshu_gateway.main:app", "--host", "127.0.0.1", "--port", str(a.port)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            for _ in range(300):
                try:
                    call(a.port, "/v1/models", method="GET")
                    break
                except Exception:
                    time.sleep(1)
            texts = []
            for i in range(a.cycles + 1):
                r = call(a.port, "/v1/chat/completions", {"model": name, "messages": [{"role": "user", "content": "Count from 1 to 12."}], "max_tokens": 48, "temperature": 0})
                texts.append(r["choices"][0]["message"]["content"])
                print("cycle", i, repr(texts[-1][:80]))
                if i < a.cycles:
                    try:
                        print("unload", call(a.port, f"/v1/models/unload/{name}"))
                    except urllib.error.HTTPError as e:
                        print("unload failed", e.code, e.read()[:200])
                        sys.exit(1)
            ok = len(set(texts)) == 1 and texts[0]
            print("RESULT", "PASS" if ok else "FAIL", "complete")
            sys.exit(0 if ok else 1)
        finally:
            p.terminate()


main()
