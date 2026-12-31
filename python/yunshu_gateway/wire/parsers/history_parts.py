"""The parts agent histories put into ``content`` that are no content: earlier thinking, and Anthropic-style tool
blocks from converters. Each becomes the message field the chat template reads, so a long conversation is not
ended by a part the engine would have to refuse.

Spellings: ``thinking`` (Anthropic; Mistral nests text parts), ``redacted_thinking``, ``reasoning`` (Vercel AI
SDK: ``text``; LangChain: ``reasoning``), ``reasoning_text`` (Responses), ``reasoning_content`` (Bedrock through
LangChain), ``tool_use`` and ``tool_result``.
"""

from __future__ import annotations

import json
from typing import Any

_THINKING = ("thinking", "reasoning", "reasoning_text", "reasoning_content")


def _words(value: Any) -> str:
    """The text of a thinking part's value: a string, ``{"text": ...}`` or a list of those."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return _words(value.get("text"))
    if isinstance(value, list):
        return "".join(_words(v) for v in value)
    return ""


def _thought(part: dict) -> str:
    for key in ("thinking", "reasoning", "reasoning_content", "text", "summary"):
        if text := _words(part.get(key)):
            return text
    return ""


def _assistant(message: dict, parts: list) -> dict:
    kept: list = []
    thought: list[str] = []
    calls: list[dict] = []
    for part in parts:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in _THINKING:
            thought.append(_thought(part))
        elif kind == "tool_use" and part.get("id") and part.get("name"):
            calls.append(
                {
                    "id": part["id"],
                    "type": "function",
                    "function": {
                        "name": part["name"],
                        "arguments": json.dumps(
                            part.get("input") or {}, ensure_ascii=False
                        ),
                    },
                }
            )
        elif kind != "redacted_thinking":
            kept.append(part)
    out = {**message, "content": kept or ""}
    said = "\n".join(t for t in thought if t)
    # the message's own field wins over its parts
    if said and not (message.get("reasoning_content") or message.get("reasoning")):
        out["reasoning_content"] = said
    had = list(message.get("tool_calls") or [])
    ids = {c.get("id") for c in had if isinstance(c, dict)}
    # LangChain and LiteLLM send a call both ways: once is enough
    if added := [c for c in calls if c["id"] not in ids]:
        out["tool_calls"] = had + added
    return out


def _user(message: dict, parts: list) -> list[dict]:
    results: list[dict] = []
    rest: list = []
    for part in parts:
        if (
            isinstance(part, dict)
            and part.get("type") == "tool_result"
            and part.get("tool_use_id")
        ):
            said = part.get("content")
            results.append(
                {
                    "role": "tool",
                    "tool_call_id": part["tool_use_id"],
                    "content": said if isinstance(said, (str, list)) else "",
                }
            )
        else:
            rest.append(part)
    if not results:
        return [message]
    return results + ([{**message, "content": rest}] if rest else [])


def fold_history_parts(message: Any) -> list[Any]:
    """``message`` (a chat-shaped dict) as the messages it means; unchanged unless it carries such a part."""
    if not isinstance(message, dict):
        return [message]
    parts = message.get("content")
    if not isinstance(parts, list):
        return [message]
    kinds = {p.get("type") for p in parts if isinstance(p, dict)}
    role = message.get("role")
    if role == "assistant" and kinds & {*_THINKING, "redacted_thinking", "tool_use"}:
        return [_assistant(message, parts)]
    if role == "user" and "tool_result" in kinds:
        return _user(message, parts)
    return [message]


def fold_history(data: Any) -> Any:
    """A request body with every message of ``messages`` folded."""
    if not (isinstance(data, dict) and isinstance(data.get("messages"), list)):
        return data
    folded = [m for message in data["messages"] for m in fold_history_parts(message)]
    return {**data, "messages": folded}
