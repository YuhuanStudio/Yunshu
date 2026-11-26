"""Why a scripted agent task did not run its tool: a gateway miss, or the model answering in plain text.

Pure Python over the agent's machine-readable output and the capture proxy's JSONL (request and response body of
every call), so it unit-tests on CPU. `model_limited` is fail-closed: it returns evidence only when every part of it
is present (the request carried tools, no response of the session contains a tool call or tool-call markup, the agent
ran no tool); anything less is None, and the task stays a plain FAIL.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

MARKUP = ("<tool_call", "<function=", "<|tool_call", "[TOOL_CALLS]", "tool_call>")


def tool_events(agent: str, stdout: str) -> int | None:
    """Tools the agent ran, from its own event stream; None when this agent's stream has no tool events."""
    n = 0
    for line in stdout.splitlines():
        with contextlib.suppress(ValueError, AttributeError):
            d = json.loads(line)
            if agent == "opencode" and d.get("type") == "tool_use":
                n += 1
            if agent == "codex" and d.get("type") == "item.completed":
                if (d.get("item") or {}).get("type") not in (
                    "agent_message",
                    "reasoning",
                ):
                    n += 1
    return n if agent in ("opencode", "codex") else None


def _frames(text: str):
    for line in text.splitlines():
        if line.startswith("data:") and line.strip() != "data: [DONE]":
            with contextlib.suppress(ValueError):
                d = json.loads(line[5:])
                if isinstance(d, dict):
                    yield d


def joined(text: str) -> dict:
    """The visible text, reasoning text, finish reason and usage of a captured chat / Messages / Responses stream or
    body, with every delta joined (markup split across deltas is only visible after joining)."""
    docs = list(_frames(text))
    if not docs:
        with contextlib.suppress(ValueError):
            d = json.loads(text)
            docs = [d] if isinstance(d, dict) else []
    out = dict(visible="", reasoning="", finish=None, usage=None)
    for d in docs:
        for c in d.get("choices") or []:
            part = c.get("delta") or c.get("message") or {}
            out["visible"] += part.get("content") or ""
            out["reasoning"] += (
                part.get("reasoning_content") or part.get("reasoning") or ""
            )
            out["finish"] = c.get("finish_reason") or out["finish"]
        delta = d.get("delta") or {}
        if isinstance(delta, dict):
            out["visible"] += delta.get("text") or "" if "text" in delta else ""
            out["reasoning"] += delta.get("thinking") or ""
            out["finish"] = delta.get("stop_reason") or out["finish"]
        if d.get("type") == "response.output_text.delta":
            out["visible"] += d.get("delta") or ""
        if "reasoning" in str(d.get("type")) and "delta" in str(d.get("type")):
            out["reasoning"] += d.get("delta") or ""
        out["usage"] = d.get("usage") or out["usage"]
    return out


def response_has_tool_call(text: str) -> bool:
    """Whether a captured response (chat / Messages / Responses stream or body) holds a tool call or its raw markup."""
    j = joined(text)
    if any(m in text or m in j["visible"] or m in j["reasoning"] for m in MARKUP):
        return True
    docs = list(_frames(text))
    if not docs:
        with contextlib.suppress(ValueError):
            d = json.loads(text)
            docs = [d] if isinstance(d, dict) else []
    for d in docs:
        for c in d.get("choices") or []:
            part = c.get("delta") or c.get("message") or {}
            if part.get("tool_calls") or part.get("function_call"):
                return True
        block = d.get("content_block") or {}
        item = d.get("item") or {}
        types = {block.get("type"), item.get("type")}
        if types & {
            "tool_use",
            "server_tool_use",
            "function_call",
            "custom_tool_call",
            "local_shell_call",
        }:
            return True
    return False


def model_limited(requests_path, agent: str, stdout: str) -> dict | None:
    """Evidence that the model, not the gateway, produced no tool call; None unless all of it is there."""
    path = Path(requests_path)
    if not path.is_file():
        return None
    gens = []
    for line in path.read_text().splitlines():
        with contextlib.suppress(ValueError):
            r = json.loads(line)
            body = r.get("body")
            if (
                r.get("method") == "POST"
                and isinstance(body, dict)
                and body.get("tools")
                and body.get("tool_choice") in (None, "auto")
                and r.get("status") == 200
            ):
                gens.append(r)
    if not gens or tool_events(agent, stdout) != 0:
        return None
    if any(response_has_tool_call(r.get("resp_body") or "") for r in gens):
        return None
    last = joined(gens[-1].get("resp_body") or "")
    if not last["visible"].strip() or last["finish"] not in ("stop", "end_turn"):
        # an empty reply that ended normally is a swallowed call (a parser miss), not a model choice
        return None
    return dict(
        final_reply_chars=len(last["visible"]),
        final_reasoning_chars=len(last["reasoning"]),
        final_finish=last["finish"],
        final_usage=last["usage"],
        requests_with_tools=len(gens),
        tools_offered=len(gens[0]["body"]["tools"]),
        tool_choice=gens[0]["body"].get("tool_choice"),
        agent_tool_events=0,
        finding="tools were offered, no response held a tool call or its markup: the model answered in text",
    )
