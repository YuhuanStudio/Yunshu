"""``tool_parse``: tool-call parsing of a served model has the right shape, plain and streamed.

Per case (prompt, tool_choice, expected number of calls): the number of calls is exactly the expected one, the finish
reason is ``tool_calls`` if and only if there are calls, every call has an id, the type ``function``, a declared name
and arguments that parse as a JSON object satisfying the tool's ``required`` keys and property types, and the answer
text carries no raw tool markup. A case that expects no call proves the parser does not invent one. The streamed
answer must carry the same calls as the plain one. A card that declares no tool support makes the cell N/A.

    [cell.tool_call_parse]
    kind = "tool_parse"
    tools = [{type = "function", function = {name = "get_weather", parameters = {...}}}]
    case = [{name = "one", prompt = "What is the weather in Paris?", expect_calls = 1, tool_choice = "auto"}]
    # a case with `trait = "parallel_tools"` runs only on models whose catalog entry declares it
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..spec import Cell
from . import Ctx, Fail, Outcome, register
from . import _wire as w

MARKUP = re.compile(r"</?tool_call>|<function=|<parameter=|\[TOOL_CALLS\]|<\|tool_call")
_TYPES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def validate(cell: Cell) -> None:
    p = cell.params
    if not p.get("tools") or not isinstance(p["tools"], list):
        raise ValueError("tool_parse needs `tools`")
    cases = p.get("case")
    if not cases or not isinstance(cases, list):
        raise ValueError("tool_parse needs a non-empty `case` list")
    for c in cases:
        if not {"name", "prompt", "expect_calls"} <= set(c):
            raise ValueError("a case needs name, prompt and expect_calls")
        if set(c) - {
            "name",
            "prompt",
            "expect_calls",
            "tool_choice",
            "parallel",
            "thinking",
            "max_tokens",
            "trait",
        }:
            raise ValueError(f"case {c.get('name')}: unknown keys")
        if c.get("thinking", "off") not in ("off", "on"):
            raise ValueError("thinking is off or on")


def _schema(tools: list[dict]) -> dict[str, dict]:
    return {t["function"]["name"]: t["function"].get("parameters") or {} for t in tools}


def check_calls(g: w.Gen, tools: list[dict], expect: int, label: str) -> list[str]:
    """Problems with one answer's tool calls (pure; unit-tested with negative controls)."""
    bad = []
    schemas = _schema(tools)
    n = len(g.tool_calls)
    if n != expect:
        bad.append(
            f"{label}: {n} tool call(s), expected {expect} (finish {g.finish!r}, text {g.content[:80]!r})"
        )
    if (g.finish == "tool_calls") != (n > 0):
        bad.append(
            f"{label}: finish_reason {g.finish!r} does not match {n} tool call(s)"
        )
    if MARKUP.search(g.content):
        bad.append(f"{label}: raw tool-call markup left in the answer text")
    for i, tc in enumerate(g.tool_calls):
        f = tc.get("function") or {}
        if not tc.get("id") or tc.get("type") != "function":
            bad.append(f"{label}: call {i} lacks an id or type function")
        if f.get("name") not in schemas:
            bad.append(
                f"{label}: call {i} names {f.get('name')!r}, not a declared tool"
            )
            continue
        try:
            args = json.loads(f.get("arguments") or "")
        except ValueError:
            bad.append(
                f"{label}: call {i} arguments are not JSON: {f.get('arguments')!r:.80}"
            )
            continue
        if not isinstance(args, dict):
            bad.append(f"{label}: call {i} arguments are not an object")
            continue
        sch = schemas[f["name"]]
        for k in sch.get("required", []):
            if k not in args:
                bad.append(f"{label}: call {i} lacks required argument {k!r}")
        for k, v in args.items():
            t = (sch.get("properties", {}).get(k) or {}).get("type")
            ok = t not in _TYPES or (
                isinstance(v, _TYPES[t])
                and not (t in ("integer", "number") and isinstance(v, bool))
            )
            if not ok:
                bad.append(f"{label}: call {i} argument {k!r} is not a {t}")
    return bad


def same_calls(a: w.Gen, b: w.Gen, label: str) -> list[str]:
    def key(g):
        return [(t["function"]["name"], json.loads(t["function"]["arguments"] or "null")) for t in g.tool_calls
                if (t.get("function") or {}).get("arguments", "").strip().startswith(("{", "["))]  # fmt: skip

    return (
        []
        if key(a) == key(b)
        else [f"{label}: the streamed tool calls differ from the plain ones"]
    )


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    c = w.card(ctx)
    if not ((c.get("yunshu") or {}).get("tools") or {}).get("supported"):
        return Outcome("N/A", ["card declares no tool support"])
    p = cell.params
    bad, rows = [], []
    traits = set((ctx.model or {}).get("traits", ()))
    for case in p["case"]:
        if case.get("trait") and case["trait"] not in traits:
            rows.append([case["name"], "skipped", f"model lacks trait {case['trait']}"])
            continue
        req = {"messages": w.messages(case["prompt"]), "tools": p["tools"], "tool_choice": case.get("tool_choice", "auto"),
               "max_tokens": int(case.get("max_tokens", 1200))}  # fmt: skip
        if "parallel" in case:
            req["parallel_tool_calls"] = bool(case["parallel"])
        if case.get("thinking", "off") == "off":
            req.update(w.thinking_off(c))
        else:
            req["reasoning_effort"] = (
                "low"
                if "low"
                in ((c.get("yunshu") or {}).get("reasoning") or {}).get(
                    "effort_levels", []
                )
                else None
            )
            req = {k: v for k, v in req.items() if v is not None}
        g = w.chat(ctx, req)
        s = w.chat(ctx, req, stream=True)
        label = case["name"]
        bad += check_calls(g, p["tools"], int(case["expect_calls"]), label)
        bad += check_calls(
            s, p["tools"], int(case["expect_calls"]), f"{label} (stream)"
        )
        if not bad:
            bad += same_calls(g, s, label)
        rows.append([label, len(g.tool_calls), len(s.tool_calls), g.finish])
    if bad:
        raise Fail("; ".join(bad))
    return Outcome(evidence={"cases": rows})


register("tool_parse", run, validate)
