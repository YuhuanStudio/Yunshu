"""Chat-shaped tool conversion for realtime text responses."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _chat_tools(tools: list[dict]) -> list[dict]:
    """Realtime's flat function tools in the chat-completions shape the engine's chat
    template renders natively."""
    out = []
    for t in tools or []:
        if t.get("type", "function") != "function" or not t.get("name"):
            continue
        fn = {"name": t["name"]}
        if t.get("description"):
            fn["description"] = t["description"]
        fn["parameters"] = t.get("parameters") or {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn})
    return out


def _chat_tool_choice(choice):
    """Realtime ``{"type": "function", "name": X}`` -> chat ``{"type": "function",
    "function": {"name": X}}``; strings pass through."""
    if isinstance(choice, dict) and choice.get("name") and "function" not in choice:
        return {"type": "function", "function": {"name": choice["name"]}}
    return choice
