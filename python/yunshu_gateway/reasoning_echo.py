"""The reasoning that led to a tool call, for the turn that sends the call back without it.

Many chat clients drop ``reasoning_content`` when they replay an assistant turn. The template then
renders a different prompt than the tokens generated (the cache is lost from there) and the model
reads a call with no plan behind it. The reasoning is remembered under the call id, which is
random per reply, and put back when the client sent none. A client that sends the field, even
empty, is left alone."""

from __future__ import annotations

import threading
from collections import OrderedDict

MAX_CALLS = 4096
MAX_CHARS = 16 * 1024 * 1024

_lock = threading.Lock()
_reasoning: OrderedDict[str, str] = OrderedDict()
_chars = 0


def remember(call_id: str, reasoning: str) -> None:
    global _chars
    if not reasoning or len(reasoning) > MAX_CHARS:
        return
    with _lock:
        _chars += len(reasoning) - len(_reasoning.pop(call_id, ""))
        _reasoning[call_id] = reasoning
        while len(_reasoning) > MAX_CALLS or _chars > MAX_CHARS:
            _chars -= len(_reasoning.popitem(last=False)[1])


def restore(messages: list[dict]) -> None:
    """Give each assistant tool-call turn that has no ``reasoning_content`` key the one it had."""
    for message in messages:
        calls = message.get("tool_calls")
        if not calls or message.get("role") != "assistant":
            continue
        if "reasoning_content" in message:
            continue
        with _lock:
            found = next(
                (r for c in calls if (r := _reasoning.get(c.get("id") or ""))), None
            )
        if found:
            message["reasoning_content"] = found
