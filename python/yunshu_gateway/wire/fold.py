"""Non-stream bodies are a fold of the stream: the same events, accumulated into one completion."""

from __future__ import annotations

from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from typing import Any

from .events import Event


@dataclass
class Completion:
    text: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(
        default_factory=list
    )  # {id, name, arguments}
    usage: dict | None = None  # OpenAI usage dict
    timing: dict | None = None
    finish: str = "stop"


async def fold(events: AsyncIterable[Event]) -> Completion:
    """Accumulate canonical events (see ``chat_chunks``) into a :class:`Completion`."""
    out = Completion()
    async for ev in events:
        if ev.kind == "text":
            out.text += ev.text
        elif ev.kind == "reasoning":
            out.reasoning += ev.text
        elif ev.kind == "tool_call":
            out.tool_calls.append(ev.tool)
        elif ev.kind == "usage":
            out.usage = ev.output
        elif ev.kind == "timing":
            out.timing = ev.output
        elif ev.kind == "finish":
            out.finish = ev.text
    return out
