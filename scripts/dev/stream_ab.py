#!/usr/bin/env python3
"""Real-server streaming A/B: one model, two source trees, byte-compare the SSE of chat, responses
and anthropic on the same greedy prompts (ids and timestamps normalised).

    stream_ab.py --model DIR --base PYDIR_A --cand PYDIR_B [--port 18995]

Run it through gpuq (it loads the model twice, one server at a time). Exit 0 only when every cell
is byte-equal and every stream completed.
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
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

NORM = [
    (
        re.compile(r"(chatcmpl|cmpl|resp|msg|rs|fc|call|toolu)[-_][0-9A-Za-z]{8,}"),
        r"\1-ID",
    ),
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
    # pre-wire/ tool-call ids were the index ("call_0"); they are unique per request now (CHANGELOG)
    (re.compile(r"\bcall_[0-9]{1,3}\b"), "call-ID"),
    (re.compile(r'"request_id": ?"[^"]*"'), '"request_id": "R"'),
    (re.compile(r'"responseId": ?"[0-9a-f]{22}"'), '"responseId": "R"'),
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


# non-stream bodies, the legacy completions API and Gemini: every protocol, both modes
_Q = "Count from 1 to 8 separated by commas."
_WEATHER = "Use the tool to get the weather in Paris."
_FN = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": TOOL["input_schema"]},
}
for _stream in (False,):
    CASES.append(
        (
            "chat",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": _Q}],
                "max_tokens": 48,
                "temperature": 0,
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
                "stop": ["7"],
            },
        )
    )
    CASES.append(
        (
            "chat",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": _WEATHER}],
                "max_tokens": 96,
                "temperature": 0,
                "tools": [_FN],
            },
        )
    )
    CASES.append(
        (
            "chat",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": _Q}],
                "max_tokens": 24,
                "temperature": 0,
                "logprobs": True,
                "top_logprobs": 2,
            },
        )
    )
    CASES.append(
        (
            "chat",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": _Q}],
                "max_tokens": 24,
                "temperature": 0,
                "logprobs": True,
                "top_logprobs": 2,
                "stream": True,
            },
        )
    )
    CASES.append(
        (
            "chat",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": _Q}],
                "max_tokens": 24,
                "temperature": 0,
                "n": 2,
            },
        )
    )
    CASES.append(
        (
            "responses",
            "/v1/responses",
            {"input": _Q, "max_output_tokens": 48, "temperature": 0},
        )
    )
    CASES.append(
        (
            "responses",
            "/v1/responses",
            {
                "input": _WEATHER,
                "max_output_tokens": 96,
                "temperature": 0,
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
    CASES.append(
        (
            "anthropic",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": _Q}],
                "max_tokens": 48,
                "temperature": 0,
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
                "stop_sequences": ["7"],
            },
        )
    )
    CASES.append(
        (
            "anthropic",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": _WEATHER}],
                "max_tokens": 96,
                "temperature": 0,
                "tools": [TOOL],
            },
        )
    )
    CASES.append(
        (
            "completions",
            "/v1/completions",
            {"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0},
        )
    )
    CASES.append(
        (
            "completions",
            "/v1/completions",
            {
                "prompt": "The capital of France is",
                "max_tokens": 16,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
    )
    CASES.append(
        (
            "completions",
            "/v1/completions",
            {
                "prompt": "The capital of France is",
                "max_tokens": 8,
                "temperature": 0,
                "logprobs": 2,
            },
        )
    )
    CASES.append(
        (
            "ollama",
            "/api/chat",
            {
                "messages": [{"role": "user", "content": _Q}],
                "options": {"temperature": 0, "num_predict": 48},
                "stream": False,
            },
        )
    )
    CASES.append(
        (
            "ollama",
            "/api/generate",
            {
                "prompt": _Q,
                "options": {"temperature": 0, "num_predict": 48},
                "stream": False,
            },
        )
    )
    CASES.append(
        (
            "ollama",
            "/api/chat",
            {
                "messages": [{"role": "user", "content": _WEATHER}],
                "options": {"temperature": 0, "num_predict": 96},
                "stream": False,
                "tools": [_FN],
            },
        )
    )
    CASES.append(
        (
            "ollama",
            "/api/chat",
            {
                "messages": [{"role": "user", "content": _WEATHER}],
                "options": {"temperature": 0, "num_predict": 96},
                "stream": True,
                "tools": [_FN],
            },
        )
    )
    _gem = {
        "contents": [{"role": "user", "parts": [{"text": _Q}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 48},
    }
    CASES.append(("gemini", "/v1beta/models/{model}:generateContent", _gem))
    CASES.append(
        ("gemini", "/v1beta/models/{model}:streamGenerateContent?alt=sse", _gem)
    )
    CASES.append(
        (
            "gemini",
            "/v1beta/models/{model}:generateContent",
            {
                **_gem,
                "tools": [
                    {
                        "functionDeclarations": [
                            {"name": "get_weather", "parameters": TOOL["input_schema"]}
                        ]
                    }
                ],
                "contents": [{"role": "user", "parts": [{"text": _WEATHER}]}],
            },
        )
    )


# Responses + Anthropic: both modes, n>1, forced / none tool_choice, length-incomplete
_RT = [{"type": "function", "name": "get_weather", "parameters": TOOL["input_schema"]}]
for _st in (False, True):
    _sx = {"stream": True} if _st else {}
    CASES.append(
        (
            "responses",
            "/v1/responses",
            {"input": _Q, "max_output_tokens": 6, "temperature": 0, **_sx},
        )
    )
    CASES.append(
        (
            "anthropic",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": _Q}],
                "max_tokens": 6,
                "temperature": 0,
                **_sx,
            },
        )
    )
    CASES.append(
        (
            "responses",
            "/v1/responses",
            {
                "input": _WEATHER,
                "max_output_tokens": 96,
                "temperature": 0,
                "tools": _RT,
                "tool_choice": "none",
                **_sx,
            },
        )
    )
    CASES.append(
        (
            "anthropic",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": _WEATHER}],
                "max_tokens": 96,
                "temperature": 0,
                "tools": [TOOL],
                "tool_choice": {"type": "none"},
                **_sx,
            },
        )
    )
    CASES.append(
        (
            "responses",
            "/v1/responses",
            {
                "input": _WEATHER,
                "max_output_tokens": 96,
                "temperature": 0,
                "tools": _RT,
                "tool_choice": "required",
                **_sx,
            },
        )
    )
    CASES.append(
        (
            "responses",
            "/v1/responses",
            {
                "input": _WEATHER,
                "max_output_tokens": 96,
                "temperature": 0,
                "tools": _RT,
                "tool_choice": {"type": "function", "name": "get_weather"},
                **_sx,
            },
        )
    )
    CASES.append(
        (
            "anthropic",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": _WEATHER}],
                "max_tokens": 96,
                "temperature": 0,
                "tools": [TOOL],
                "tool_choice": {"type": "any"},
                **_sx,
            },
        )
    )
    CASES.append(
        (
            "anthropic",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": _WEATHER}],
                "max_tokens": 96,
                "temperature": 0,
                "tools": [TOOL],
                "tool_choice": {"type": "tool", "name": "get_weather"},
                **_sx,
            },
        )
    )
CASES.append(
    (
        "responses",
        "/v1/responses",
        {"input": _Q, "max_output_tokens": 24, "temperature": 0.7, "seed": 5, "n": 2},
    )
)
CASES.append(
    (
        "responses",
        "/v1/responses",
        {
            "input": _Q,
            "max_output_tokens": 24,
            "temperature": 0,
            "top_logprobs": 2,
            "include": ["message.output_text.logprobs"],
        },
    )
)


# legacy completions: echo, echo + logprobs, n, best_of, several prompts, stop, stream n=2
_CP = "The capital of France is"
for _body in (
    {"echo": True},
    {"echo": True, "logprobs": 2},
    {"echo": True, "logprobs": 2, "stream": True},
    {"n": 2, "temperature": 0.7, "seed": 3},
    {"n": 2, "temperature": 0.7, "seed": 3, "stream": True},
    {"best_of": 3, "temperature": 0.7, "seed": 3},
    {"best_of": 3, "temperature": 0.7, "seed": 3, "logprobs": 1},
    {"prompt": ["The capital of France is", "2+2="]},
    {"stop": ["."]},
    {"stop": ["."], "stream": True},
    {"max_tokens": 0},
    {"logprobs": 3, "stream": True},
):
    CASES.append(
        (
            "completions",
            "/v1/completions",
            {"prompt": _CP, "max_tokens": 12, "temperature": 0, **_body},
        )
    )


def serve(pydir, model, port):
    env = dict(_hermetic.scrub()[0], PYTHONPATH=pydir, YUNSHU_MODEL=model)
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
        env=_hermetic.server_env(declared=env),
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
                raise SystemExit("server died on start") from None
            time.sleep(1)
    p.terminate()
    raise SystemExit("server start timeout")


def collect(port, model, api, path, body):
    body = body if api == "gemini" else dict(body, model=model)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path.format(model=model)}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    raw = urllib.request.urlopen(req, timeout=300).read().decode()
    for rx, rep in NORM:
        raw = rx.sub(rep, raw)
    return raw


def run_tree(pydir, model, port):
    # each tree gets its own empty APC directory: a checkpoint the first tree persisted would
    # otherwise make the second tree's identical prompts cache hits
    apc = tempfile.mkdtemp(prefix="stream_ab_apc_", dir=os.environ.get("STREAM_AB_TMP"))
    os.environ["YUNSHU_APC_DISK_DIR"] = apc
    p = serve(pydir, model, port)
    try:
        return [collect(port, model, *c) for c in CASES]
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
        shutil.rmtree(apc, ignore_errors=True)


def canon(raw):
    """Key-order-insensitive form: every JSON object (a whole body, or each SSE data: line) re-dumped sorted."""

    def one(t):
        try:
            return json.dumps(json.loads(t), sort_keys=True)
        except Exception:
            return t

    out = []
    for ln in raw.split("\n"):
        if ln.startswith("data:"):
            out.append("data: " + one(ln[5:].strip()))
        else:
            out.append(one(ln) if ln.startswith("{") else ln)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument(
        "--dump",
        help="directory for the raw (normalised) base/cand bytes of every cell",
    )
    ap.add_argument("--apis", help="comma list: only the cells of these protocols")
    a = ap.parse_args()
    if a.apis:
        CASES[:] = [c for c in CASES if c[0] in a.apis.split(",")]
    base = run_tree(a.base, a.model, a.port)
    cand = run_tree(a.cand, a.model, a.port)
    bad = 0
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
        for n, (x, y) in enumerate(zip(base, cand, strict=False)):
            for tag, t in (("base", x), ("cand", y)):
                with open(os.path.join(a.dump, f"{n:03d}.{tag}.txt"), "w") as f:
                    f.write(t)
    for n, (c, x, y) in enumerate(zip(CASES, base, cand, strict=False)):
        done = (
            ("[DONE]" in y)
            or ("message_stop" in y)
            or ("response.completed" in y)
            or ('"done": true' in y)
            or (
                "[DONE]" not in y
                and y.lstrip().startswith("{")
                and '"error"' not in y[:40]
            )
            or ("data:" in y and "responseId" in y and "finishReason" in y)
        )
        ok = x == y and done and x
        order_only = not ok and done and x and canon(x) == canon(y)
        bad += not ok
        print(
            ("EQUAL " if ok else "ORDER " if order_only else "DIFF  "),
            n,
            c[0],
            json.dumps(c[2])[:90],
            len(x),
            len(y),
            "complete" if done else "INCOMPLETE",
        )
        if not ok:
            i = next(
                (k for k, (a, b) in enumerate(zip(x, y, strict=False)) if a != b),
                min(len(x), len(y)),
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


if __name__ == "__main__":
    main()
