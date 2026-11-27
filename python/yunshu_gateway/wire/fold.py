"""Non-stream bodies are a fold of the stream: the same events, accumulated into one completion."""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from ..usage_shapes import openai_usage
from .encoders.chat import ChatEncoder, final_finish, format_chat_logprobs
from .events import Event
from .pipeline import OutputEvents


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
    logprobs: list[dict[str, Any]] = field(
        default_factory=list
    )  # one entry per generated token: {token, logprob, bytes, top_logprobs}


async def fold(events: AsyncIterable[Event]) -> Completion:
    """Accumulate canonical events (see ``canonical``) into a :class:`Completion`."""
    out = Completion()
    async for ev in events:
        if ev.logprobs:
            out.logprobs.extend(ev.logprobs)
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


async def canonical(events: OutputEvents, enc: ChatEncoder) -> AsyncIterator[Event]:
    """The canonical events of one chat generation (Ollama and Gemini encode these).

    Event kinds: ``reasoning`` / ``text`` (``text``), ``tool_call`` (``tool`` = {id, name,
    arguments}), ``usage`` (``output`` = OpenAI usage dict), ``finish`` (``text`` = the OpenAI finish
    reason). Tool-call fragments are folded into whole calls (both protocols carry complete
    arguments), emitted right before the finish."""
    calls: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    args_streamed = False
    async for ev in events:
        k = ev.kind
        if k == "tool_start":
            cur = {"id": ev.tool.id, "name": ev.tool.name, "arguments": ""}
            args_streamed = False
        elif k == "tool_args":
            if cur is not None:
                cur["arguments"] += ev.text
            args_streamed = True
        elif k == "tool_call":
            if cur is None:
                cur = {"id": ev.tool.id, "name": ev.tool.name, "arguments": ""}
            if not args_streamed:
                cur["arguments"] = (ev.tool.arguments or "").strip()
            calls.append(cur)
            cur = None
            args_streamed = False
        elif k == "logprobs":
            lp = _token_logprobs(ev, enc)
            if lp:
                yield Event(kind="logprobs", logprobs=lp)
        elif k in ("text", "reasoning") and (ev.text or ev.logprobs):
            yield Event(kind=k, text=ev.text, logprobs=_token_logprobs(ev, enc))
    for call in calls:
        yield Event(kind="tool_call", tool=call)
    st = events.state
    enc.sync(st)
    p, c, r, cached = enc.usage_numbers(st)
    yield Event(kind="usage", output=openai_usage(p, c, r, cached))
    yield Event(kind="finish", text=final_finish(st, bool(calls)))


def _token_logprobs(ev: Event, enc: ChatEncoder) -> list[dict] | None:
    """The per-token logprobs of an output event in OpenAI's token shape, or None."""
    if not ev.logprobs:
        return None
    fmt = format_chat_logprobs(
        ev.logprobs, tokenizer=enc.tokenizer, top_logprobs=enc.top_logprobs_limit
    )
    return fmt["content"] if fmt else None


def parse_arguments(raw: Any) -> dict:
    """A tool call's arguments as an object (the chat wire carries a JSON string)."""
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw or "{}")
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}
