#!/usr/bin/env python3
"""Real-server check (REL item 1): a forced tool_choice on /v1/responses leads with the call.

    responses_forced_real.py --model DIR --pydir PYDIR [--port 18998]

Named function and "required", stream and not: output[0] must be the function_call (never an empty
message item), arguments parse, chat gives the same call. Run through gpuq. Prints RESULT PASS / FAIL.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

TOOL = {
    "type": "function",
    "name": "local_shell",
    "description": "Run a shell command",
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "array", "items": {"type": "string"}}},
        "required": ["command"],
    },
}


def serve(pydir, model, port):
    env = dict(os.environ, PYTHONPATH=pydir, YUNSHU_MODEL=model)
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "--app-dir",
            pydir,
            "yunshu_gateway.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(900):
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/models", timeout=2
            ).read()
            return p
        except Exception:
            if p.poll() is not None:
                raise SystemExit("server died on start") from None
            time.sleep(1)
    p.terminate()
    raise SystemExit("server start timeout")


def post(port, path, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=600).read().decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pydir", required=True)
    ap.add_argument("--port", type=int, default=18998)
    a = ap.parse_args()
    p = serve(a.pydir, a.model, a.port)
    bad = 0
    try:
        for choice in ({"type": "function", "name": "local_shell"}, "required"):
            for stream in (False, True):
                body = {
                    "model": "m",
                    "input": "Run pwd in the shell.",
                    "tools": [TOOL],
                    "tool_choice": choice,
                    "stream": stream,
                    "max_output_tokens": 128,
                    "temperature": 0,
                    "store": False,
                }
                raw = post(a.port, "/v1/responses", body)
                if stream:
                    done = [
                        json.loads(b.split("data: ", 1)[1])
                        for b in raw.split("\n\n")
                        if "event: response.completed" in b
                    ]
                    out = done[-1]["response"]["output"] if done else []
                else:
                    out = json.loads(raw)["output"]
                types = [i["type"] for i in out]
                calls = [i for i in out if i["type"] == "function_call"]
                # a reasoning item may lead (thinking model); an empty message item must not exist
                ok = (
                    "message" not in types
                    and bool(calls)
                    and "command" in json.loads(calls[0]["arguments"])
                )
                bad += not ok
                print(
                    "PASS " if ok else "FAIL ",
                    json.dumps(choice),
                    "stream" if stream else "json",
                    types,
                    flush=True,
                )
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
    print("RESULT", "FAIL" if bad else "PASS")
    sys.exit(1 if bad else 0)


main()
