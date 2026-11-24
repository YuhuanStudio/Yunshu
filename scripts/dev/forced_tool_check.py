#!/usr/bin/env python3
"""Real-server check: a forced tool_choice always produces the forced call on every protocol, both
modes, on a prompt that does not invite the tool (grammar + ToolCallStreamer, no assistant prefill).

    forced_tool_check.py --model DIR --pydir PYDIR [--port 18996]

Run it through gpuq. Exit 0 only when every cell carries a call named get_weather with JSON
arguments naming a city.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import stream_ab  # noqa: E402

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
Q = "Say hello in five words."


def post(port, path, body, stream):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    return urllib.request.urlopen(req, timeout=300).read().decode()


def calls_from(api, raw, stream):
    """(name, arguments-string) pairs."""
    out = []
    if not stream:
        d = json.loads(raw)
        if api == "responses":
            out = [
                (i["name"], i["arguments"])
                for i in d["output"]
                if i["type"] == "function_call"
            ]
        elif api == "anthropic":
            out = [
                (b["name"], json.dumps(b["input"]))
                for b in d["content"]
                if b["type"] == "tool_use"
            ]
        else:
            for c in d["choices"]:
                for t in c["message"].get("tool_calls") or []:
                    out.append((t["function"]["name"], t["function"]["arguments"]))
        return out
    objs = []
    for line in raw.splitlines():
        if line.startswith("data:") and "[DONE]" not in line:
            objs.append(json.loads(line[5:]))
    if api == "responses":
        out = [
            (o["item"]["name"], o["item"]["arguments"])
            for o in objs
            if o.get("type") == "response.output_item.done"
            and o["item"]["type"] == "function_call"
        ]
    elif api == "anthropic":
        names, args = {}, {}
        for o in objs:
            if o.get("type") == "content_block_start" and (
                o["content_block"]["type"] == "tool_use"
            ):
                names[o["index"]] = o["content_block"]["name"]
                args[o["index"]] = ""
            if o.get("type") == "content_block_delta" and o["index"] in names:
                args[o["index"]] += o["delta"].get("partial_json", "")
        out = [(names[i], args[i]) for i in names]
    else:
        names, args = {}, {}
        for o in objs:
            for c in o.get("choices", []):
                for t in c["delta"].get("tool_calls") or []:
                    k = t["index"]
                    if t.get("function", {}).get("name"):
                        names[k] = t["function"]["name"]
                    args[k] = args.get(k, "") + (
                        t.get("function", {}).get("arguments") or ""
                    )
        out = [(names[k], args[k]) for k in names]
    return out


def cells(model):
    rt = [{"type": "function", "name": "get_weather", "parameters": SCHEMA}]
    ct = [
        {"type": "function", "function": {"name": "get_weather", "parameters": SCHEMA}}
    ]
    at = [{"name": "get_weather", "input_schema": SCHEMA}]
    for st in (False, True):
        sx = {"stream": True} if st else {}
        yield (
            "responses-forced",
            st,
            "responses",
            "/v1/responses",
            {
                "input": Q,
                "max_output_tokens": 96,
                "temperature": 0,
                "tools": rt,
                "tool_choice": {"type": "function", "name": "get_weather"},
                **sx,
            },
        )
        yield (
            "responses-required",
            st,
            "responses",
            "/v1/responses",
            {
                "input": Q,
                "max_output_tokens": 96,
                "temperature": 0,
                "tools": rt,
                "tool_choice": "required",
                **sx,
            },
        )
        yield (
            "anthropic-tool",
            st,
            "anthropic",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": Q}],
                "max_tokens": 96,
                "temperature": 0,
                "tools": at,
                "tool_choice": {"type": "tool", "name": "get_weather"},
                **sx,
            },
        )
        yield (
            "anthropic-any",
            st,
            "anthropic",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": Q}],
                "max_tokens": 96,
                "temperature": 0,
                "tools": at,
                "tool_choice": {"type": "any"},
                **sx,
            },
        )
        yield (
            "chat-forced",
            st,
            "chat",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": Q}],
                "max_tokens": 96,
                "temperature": 0,
                "tools": ct,
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_weather"},
                },
                **sx,
            },
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pydir", required=True)
    ap.add_argument("--port", type=int, default=18996)
    a = ap.parse_args()
    p = stream_ab.serve(a.pydir, a.model, a.port)
    bad = 0
    try:
        for label, st, api, path, body in cells(a.model):
            body = dict(body, model=a.model)
            try:
                raw = post(a.port, path, body, st)
                calls = calls_from(api, raw, st)
                ok = bool(calls) and all(
                    n == "get_weather"
                    and isinstance(json.loads(g), dict)
                    and "city" in json.loads(g)
                    for n, g in calls
                )
            except Exception as e:  # a failed cell is a failure, never a skip
                calls, ok = [f"EXC {e!r}"], False
            print(
                ("OK  " if ok else "FAIL"),
                label,
                "stream" if st else "body",
                calls,
                flush=True,
            )
            bad += not ok
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
    print("RESULT", "PASS" if not bad else f"FAIL {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
