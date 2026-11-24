#!/usr/bin/env python3
"""Real-server streaming A/B: one model, two source trees, byte-compare the SSE of chat, responses
and anthropic on the same greedy prompts (ids and timestamps normalised).

    stream_ab.py --model DIR --base PYDIR_A --cand PYDIR_B [--port 18995]

Run it through gpuq (it loads the model twice, one server at a time). Exit 0 only when every cell
is byte-equal and every stream completed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

NORM = [
    (re.compile(r"(chatcmpl|resp|msg|rs|fc|call|toolu)[-_][0-9A-Za-z]{8,}"), r"\1-ID"),
    (
        re.compile(r'"(created|failed|completed|incomplete)(_at)?": ?\d+(\.\d+)?'),
        r'"\1": 0',
    ),
    (
        re.compile(
            r'"([A-Za-z_]*_ms|[A-Za-z_]*_tps|[A-Za-z_]*per_second|t0_wall|arrive|admit|done|first_token|last_token|prefill_start|gateway_[a-z_]+|model_lease[a-z_]*|[a-z_]*duration[a-z_]*)": ?[0-9.eE+-]+'
        ),
        r'"\1": 0',
    ),
    (re.compile(r'"request_id": ?"[^"]*"'), '"request_id": "R"'),
    (re.compile(r'"created_at": ?"[^"]+"'), '"created_at": "T"'),
    # per-phase timings of the x_yunshu block: names change with the engine, values never repeat
    (
        re.compile(r'"(offsets_ms|durations_ms|milestones_ms)": ?\{[^{}]*\}'),
        r'"\1": {}',
    ),
]
TOOL = {
    "name": "get_weather",
    "description": "weather",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}
CASES = []
for q in (
    "Say hello in five words.",
    "Count from 1 to 8 separated by commas.",
    "What is 17*23? Answer with just the number.",
):
    CASES.append(
        (
            "chat",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": q}],
                "max_tokens": 48,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
    )
    CASES.append(
        (
            "responses",
            "/v1/responses",
            {"input": q, "max_output_tokens": 48, "temperature": 0, "stream": True},
        )
    )
    CASES.append(
        (
            "anthropic",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": q}],
                "max_tokens": 48,
                "temperature": 0,
                "stream": True,
            },
        )
    )
CASES.append(
    (
        "chat",
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "Count 1 to 20."}],
            "max_tokens": 40,
            "temperature": 0,
            "stream": True,
            "stop": ["7"],
        },
    )
)
CASES.append(
    (
        "anthropic",
        "/v1/messages",
        {
            "messages": [{"role": "user", "content": "Count 1 to 20."}],
            "max_tokens": 40,
            "temperature": 0,
            "stream": True,
            "stop_sequences": ["7"],
        },
    )
)
CASES.append(
    (
        "responses",
        "/v1/responses",
        {
            "input": "Count 1 to 20.",
            "max_output_tokens": 40,
            "temperature": 0,
            "stream": True,
            "stop": ["7"],
        },
    )
)
CASES.append(
    (
        "anthropic",
        "/v1/messages",
        {
            "messages": [
                {"role": "user", "content": "Use the tool to get the weather in Paris."}
            ],
            "max_tokens": 96,
            "temperature": 0,
            "stream": True,
            "tools": [TOOL],
        },
    )
)
CASES.append(
    (
        "chat",
        "/v1/chat/completions",
        {
            "messages": [
                {"role": "user", "content": "Use the tool to get the weather in Paris."}
            ],
            "max_tokens": 96,
            "temperature": 0,
            "stream": True,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": TOOL["input_schema"],
                    },
                }
            ],
        },
    )
)
CASES.append(
    (
        "responses",
        "/v1/responses",
        {
            "input": "Use the tool to get the weather in Paris.",
            "max_output_tokens": 96,
            "temperature": 0,
            "stream": True,
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": TOOL["input_schema"],
                }
            ],
        },
    )
)


for q in ("Say hello in five words.", "What is 17*23? Answer with just the number."):
    CASES.append(
        (
            "ollama",
            "/api/chat",
            {
                "messages": [{"role": "user", "content": q}],
                "options": {"temperature": 0, "num_predict": 48},
                "stream": True,
            },
        )
    )
    CASES.append(
        (
            "ollama",
            "/api/generate",
            {
                "prompt": q,
                "options": {"temperature": 0, "num_predict": 48},
                "stream": True,
            },
        )
    )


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
    for _ in range(600):
        try:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/models", timeout=2
            ).read()
            return p
        except Exception:
            if p.poll() is not None:
                raise SystemExit("server died on start")
            time.sleep(1)
    p.terminate()
    raise SystemExit("server start timeout")


def collect(port, model, api, path, body):
    body = dict(body, model=model)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    raw = urllib.request.urlopen(req, timeout=300).read().decode()
    for rx, rep in NORM:
        raw = rx.sub(rep, raw)
    return raw


def run_tree(pydir, model, port):
    p = serve(pydir, model, port)
    try:
        return [collect(port, model, *c) for c in CASES]
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--port", type=int, default=18995)
    a = ap.parse_args()
    base = run_tree(a.base, a.model, a.port)
    cand = run_tree(a.cand, a.model, a.port)
    bad = 0
    for c, x, y in zip(CASES, base, cand):
        done = (
            ("[DONE]" in y)
            or ("message_stop" in y)
            or ("response.completed" in y)
            or ('"done": true' in y)
        )
        ok = x == y and done and x
        bad += not ok
        print(
            ("EQUAL " if ok else "DIFF  "),
            c[0],
            json.dumps(c[2])[:90],
            len(x),
            len(y),
            "complete" if done else "INCOMPLETE",
        )
        if not ok:
            i = next(
                (k for k, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))
            )
            print("  first diff at", i)
            print("  base:", x[max(0, i - 80) : i + 160].replace("\n", "|"))
            print("  cand:", y[max(0, i - 80) : i + 160].replace("\n", "|"))
    print(
        "RESULT",
        "FAIL" if bad else "PASS",
        f"({len(CASES) - bad}/{len(CASES)} cells equal) complete",
    )
    sys.exit(1 if bad else 0)


main()
