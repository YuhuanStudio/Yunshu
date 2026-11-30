"""One real server on Inkling-2-Mini, then the official `openai` SDK: chat, a stream, a tool call, a reasoning request and thinking off.

    inkling2_sdk_check.py --model DIR --out F [--timeout S]      (run only through gpuq)

Cells (each pass / fail with the reason): chat (the answer says 5), stream (content or reasoning arrives, usage and finish), tool (an `auto`
call to get_weather with a city, parsed from the model's framed JSON message), reasoning (reasoning_effort "low" returns reasoning_content
and a separate answer), thinking_off (reasoning_effort "none" returns the answer with far fewer completion tokens than "high" and no
frame marker text in the content). Exit 1 on any fail."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather of a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
FRAME = (
    "<|message_model|>",
    "<|content_text|>",
    "<|end_message|>",
    "<|content_thinking|>",
)
QUESTION = [{"role": "user", "content": "What is 2+3? Answer with just the number."}]


def check_chat(c):
    r = c.oa.chat.completions.create(model=c.model, messages=QUESTION, max_tokens=1500)
    m = r.choices[0].message
    if "5" not in (m.content or ""):
        raise AssertionError(
            f"answer {m.content!r}, finish {r.choices[0].finish_reason}"
        )
    return {
        "content": m.content[:80],
        "finish": r.choices[0].finish_reason,
        "usage": r.usage.completion_tokens,
    }


def check_stream(c):
    content, reasoning, usage, finish = "", "", None, None
    for ev in c.oa.chat.completions.create(
        model=c.model,
        messages=QUESTION,
        max_tokens=1500,
        stream=True,
        stream_options={"include_usage": True},
    ):
        usage = ev.usage or usage
        for ch in ev.choices:
            content += ch.delta.content or ""
            reasoning += getattr(ch.delta, "reasoning_content", None) or ""
            finish = ch.finish_reason or finish
    if "5" not in content or usage is None or finish is None:
        raise AssertionError(f"content {content!r} usage {usage} finish {finish}")
    if any(f in content + reasoning for f in FRAME):
        raise AssertionError("frame marker text in the stream")
    return {
        "content": content[:80],
        "reasoning_chars": len(reasoning),
        "finish": finish,
    }


def check_tool(c):
    r = c.oa.chat.completions.create(
        model=c.model,
        messages=[
            {
                "role": "user",
                "content": "What is the weather in Paris? Use the get_weather tool.",
            }
        ],
        tools=[TOOL],
        tool_choice="auto",
        max_tokens=2000,
    )
    calls = r.choices[0].message.tool_calls or []
    if not calls:
        raise AssertionError(
            f"no call: finish {r.choices[0].finish_reason} content {r.choices[0].message.content!r}"
        )
    args = json.loads(calls[0].function.arguments)
    if calls[0].function.name != "get_weather" or "city" not in args:
        raise AssertionError(f"bad call {calls[0].function}")
    return {"args": args, "finish": r.choices[0].finish_reason}


def check_reasoning(c):
    r = c.oa.chat.completions.create(
        model=c.model, messages=QUESTION, max_tokens=1500, reasoning_effort="low"
    )
    m = r.choices[0].message
    reasoning = (
        getattr(m, "reasoning_content", None)
        or (m.model_extra or {}).get("reasoning_content")
        or ""
    )
    if not reasoning.strip() or "5" not in (m.content or ""):
        raise AssertionError(f"reasoning {reasoning[:80]!r} content {m.content!r}")
    return {"reasoning_chars": len(reasoning), "content": m.content[:80]}


def check_thinking_off(c):
    def run(effort):
        r = c.oa.chat.completions.create(
            model=c.model, messages=QUESTION, max_tokens=1500, reasoning_effort=effort
        )
        m = r.choices[0].message
        return m.content or "", r.usage.completion_tokens

    high_text, high = run("high")
    off_text, off = run("none")
    if "5" not in off_text or any(f in off_text for f in FRAME):
        raise AssertionError(f"thinking off answer {off_text!r}")
    if not off < high:
        raise AssertionError(f"completion tokens: none {off} not below high {high}")
    return {"completion_tokens_none": off, "completion_tokens_high": high}


def main() -> int:
    from m3sweep_jobs import routes_make_ctx, start_server, write

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    cells: dict = {}
    srv = None
    try:
        srv = start_server(
            a.model, "inkling-sdk", ["YUNSHU_APC_DISK=0"], timeout=a.timeout
        )
        ctx = routes_make_ctx(srv, "", "vlm")
        for name, fn in (
            ("chat", check_chat),
            ("stream", check_stream),
            ("tool", check_tool),
            ("reasoning", check_reasoning),
            ("thinking_off", check_thinking_off),
        ):
            t0 = time.monotonic()
            try:
                cells[name] = {
                    "status": "pass",
                    **fn(ctx),
                    "seconds": round(time.monotonic() - t0, 1),
                }
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                cells[name] = {
                    "status": "fail",
                    "detail": f"{type(e).__name__}: {str(e)[:400]}",
                }
    finally:
        if srv:
            srv.kill()
    bad = [n for n, v in cells.items() if v["status"] != "pass"] or (
        [] if cells else ["load"]
    )
    write(
        a.out,
        {"kind": "inkling2_sdk", "cells": cells, "pass": not bad, "complete": True},
    )
    print(
        "RESULT",
        "PASS" if not bad else f"FAIL {bad}",
        json.dumps(cells)[:1500],
        flush=True,
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
