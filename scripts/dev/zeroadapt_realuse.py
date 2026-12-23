#!/usr/bin/env python3
"""Real-server use check through the official OpenAI SDK: one model, one tree, deterministic requests, one JSON result.

    zeroadapt_realuse.py --pydir TREE/python --python PY --model-dir DIR --port 18990 --out result.json

Starts ``uvicorn yunshu_gateway.main:app`` from ``--pydir`` with ``YUNSHU_MODEL=--model-dir`` and drives: a reasoning request (the
reasoning_content / content split), thinking off, a tool call with tool_choice auto and forced, and each of them streamed (greedy,
seeded). The result file holds every field a client sees; run it once per tree (base, candidate) and compare the files byte for byte
(``--compare A B``). Needs the GPU: run it through gpuq."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]
THINK = {"chat_template_kwargs": {"enable_thinking": True}}
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
COMMON = {"temperature": 0, "seed": 1}


def _reply(choice) -> dict:
    msg = choice.message
    extra = getattr(msg, "model_extra", None) or {}
    return {
        "content": msg.content,
        "reasoning_content": extra.get("reasoning_content"),
        "tool_calls": [
            {"name": c.function.name, "arguments": c.function.arguments} for c in (msg.tool_calls or [])
        ],
        "finish_reason": choice.finish_reason,
    }


def _stream(client, **kw) -> dict:
    content, reasoning, calls, finish = [], [], {}, None
    for chunk in client.chat.completions.create(stream=True, **kw):
        if not chunk.choices:
            continue
        ch = chunk.choices[0]
        d = ch.delta
        extra = getattr(d, "model_extra", None) or {}
        if d.content:
            content.append(d.content)
        if extra.get("reasoning_content"):
            reasoning.append(extra["reasoning_content"])
        for tc in d.tool_calls or []:
            slot = calls.setdefault(tc.index, {"name": "", "arguments": ""})
            if tc.function and tc.function.name:
                slot["name"] += tc.function.name
            if tc.function and tc.function.arguments:
                slot["arguments"] += tc.function.arguments
        finish = ch.finish_reason or finish
    return {
        "content": "".join(content),
        "reasoning_content": "".join(reasoning) or None,
        "tool_calls": [calls[k] for k in sorted(calls)],
        "finish_reason": finish,
    }


def run_cases(client, model: str, max_tokens: int) -> dict:
    ask = [{"role": "user", "content": "What is 17 * 23? Think it through, then answer in one sentence."}]
    weather = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]
    out: dict = {}

    def case(name, fn):
        try:
            out[name] = fn()
        except Exception as exc:  # noqa: BLE001 - a failing case is a result
            out[name] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}

    def create(**kw):
        return client.chat.completions.create(model=model, max_tokens=max_tokens, **COMMON, **kw)

    case("reasoning", lambda: _reply(create(messages=ask, extra_body=THINK).choices[0]))
    case("reasoning_stream", lambda: _stream(client, model=model, max_tokens=max_tokens, messages=ask, extra_body=THINK, **COMMON))
    case("thinking_off", lambda: _reply(create(messages=ask, extra_body=NO_THINK).choices[0]))
    case("thinking_off_stream", lambda: _stream(client, model=model, max_tokens=max_tokens, messages=ask, extra_body=NO_THINK, **COMMON))
    case("tool_auto", lambda: _reply(create(messages=weather, tools=TOOLS, tool_choice="auto", extra_body=NO_THINK).choices[0]))
    case("tool_auto_stream", lambda: _stream(client, model=model, max_tokens=max_tokens, messages=weather, tools=TOOLS, tool_choice="auto", extra_body=NO_THINK, **COMMON))
    forced = {"type": "function", "function": {"name": "get_weather"}}
    case("tool_forced", lambda: _reply(create(messages=weather, tools=TOOLS, tool_choice=forced, extra_body=NO_THINK).choices[0]))
    case("tool_forced_stream", lambda: _stream(client, model=model, max_tokens=max_tokens, messages=weather, tools=TOOLS, tool_choice=forced, extra_body=NO_THINK, **COMMON))
    return out


def serve(pydir: str, py: str, model_dir: str, port: int, log: str):
    env = dict(os.environ, PYTHONPATH=pydir, YUNSHU_MODEL=model_dir)
    env.pop("YUNSHU_MULTI_MODEL", None)
    with open(log, "w") as out:
        p = subprocess.Popen(
            [py, "-m", "uvicorn", "--app-dir", pydir, "yunshu_gateway.main:app", "--host", "127.0.0.1", "--port", str(port)],
            env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
        )  # fmt: skip
    for _ in range(900):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health/ready", timeout=2).read()
            return p
        except Exception:
            if p.poll() is not None:
                raise SystemExit(f"server died on start (see {log})") from None
            time.sleep(1)
    p.terminate()
    raise SystemExit("server start timeout")


def compare(a: str, b: str) -> int:
    with open(a) as fa, open(b) as fb:
        ra, rb = json.load(fa)["cases"], json.load(fb)["cases"]
    bad = 0
    for name in sorted(set(ra) | set(rb)):
        same = json.dumps(ra.get(name), sort_keys=True) == json.dumps(rb.get(name), sort_keys=True)
        print(f"{'SAME' if same else 'DIFF'} {name}")
        if not same:
            bad += 1
            print("  A:", json.dumps(ra.get(name), ensure_ascii=False)[:400])
            print("  B:", json.dumps(rb.get(name), ensure_ascii=False)[:400])
    print("RESULT", "IDENTICAL" if not bad else f"{bad} DIFFER")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pydir")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--model-dir")
    ap.add_argument("--port", type=int, default=18990)
    ap.add_argument("--out")
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    from openai import OpenAI

    log = f"{a.out}.server.log"
    proc = serve(a.pydir, a.python, a.model_dir, a.port, log)
    try:
        client = OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="x", timeout=900)
        model = client.models.list().data[0].id
        cases = run_cases(client, model, a.max_tokens)
    finally:
        proc.terminate()
        proc.wait(timeout=60)
    with open(log) as log_file:
        text = log_file.read()
    lines = [l for l in text.splitlines() if any(k in l for k in ("Load probe ok", "Reasoning tokens", "Turn end", "Framed-message", "Tool-call format", "no Yunshu family"))]
    with open(a.out, "w") as out:
        json.dump({"model": model, "pydir": a.pydir, "cases": cases, "profile_log": lines}, out, indent=1, ensure_ascii=False)
    print(json.dumps({k: ("error" if "error" in v else "ok") for k, v in cases.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
