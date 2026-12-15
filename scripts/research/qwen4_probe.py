"""Qwen4 behaviour probe: what the served model returns for a two-city tool request, thinking on and off (one server, M5 via gpuq).

    qwen4_probe.py --model DIR --out F

Writes one JSON file (rewritten at the end, ``"complete": true``): for each case the finish reason, the content, the reasoning and the
parsed tool calls, so a wrong call count can be told apart from a parser that dropped one. Exits 1 on any exception.
"""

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
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    },
}
PROMPT = "Get the weather in Paris and in Tokyo with the get_weather tool, one call per city."
CASES = (
    ("auto_thinking_default", {}),
    ("auto_thinking_off", {"chat_template_kwargs": {"enable_thinking": False}}),
    (
        "required_thinking_off",
        {"tool_choice": "required", "chat_template_kwargs": {"enable_thinking": False}},
    ),
)


def summarize(message, finish) -> dict:
    """The fields of a chat completion message worth reading: content, reasoning, and each parsed call."""
    data = message.model_dump() if hasattr(message, "model_dump") else dict(message)
    calls = [
        {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
        for c in (data.get("tool_calls") or [])
    ]
    return {
        "finish": finish,
        "content": data.get("content"),
        "reasoning": data.get("reasoning_content") or data.get("reasoning"),
        "n_calls": len(calls),
        "calls": calls,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    from m3sweep_jobs import routes_make_ctx, start_server, write

    res: dict = {
        "kind": "qwen4_probe",
        "model": Path(a.model).name,
        "cases": {},
        "complete": False,
    }
    srv = None
    try:
        srv = start_server(a.model, "probe", ["YUNSHU_APC_DISK=0"], timeout=a.timeout)
        ctx = routes_make_ctx(srv, "", "vlm")
        for name, extra in CASES:
            t0 = time.monotonic()
            kw = {
                "tool_choice": "auto",
                **{k: v for k, v in extra.items() if k == "tool_choice"},
            }
            body = {k: v for k, v in extra.items() if k != "tool_choice"}
            r = ctx.oa.chat.completions.create(
                model=ctx.model,
                messages=[{"role": "user", "content": PROMPT}],
                tools=[TOOL],
                max_tokens=1200,
                temperature=0,
                extra_body=body or None,
                **kw,
            )
            res["cases"][name] = {
                **summarize(r.choices[0].message, r.choices[0].finish_reason),
                "seconds": round(time.monotonic() - t0, 1),
            }
            print(name, json.dumps(res["cases"][name])[:400], flush=True)
        res["complete"] = True
        res["pass"] = True
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        res["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        res["pass"] = False
    finally:
        if srv:
            srv.kill()
    write(a.out, res)
    return 0 if res.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
