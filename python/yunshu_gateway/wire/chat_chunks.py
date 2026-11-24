"""Decode this server's own chat-completion stream into canonical events.

Ollama and Gemini ride the chat route in-process (same permission check, quota slot, model
routing, prefix cache and constrained decoding as ``/v1/chat/completions``) and re-encode what it
says; this is the one place that reads chat's SSE chunks, so neither encoder sees chat's wire
format. Tool-call fragments are folded into whole calls (both protocols carry complete
arguments), emitted right before the finish.

Event kinds: ``reasoning`` / ``text`` (``text``), ``tool_call`` (``tool`` = {id, name,
arguments}), ``usage`` (``output`` = OpenAI usage dict), ``timing`` (``output`` = the chunk's
``x_yunshu`` block), ``finish`` (``text`` = the OpenAI finish reason).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

from ..error_envelope import EngineStreamError
from .events import Event


async def sse_objects(chunks: AsyncIterable[bytes | str]) -> AsyncIterator[dict]:
    """JSON objects of the ``data:`` lines of an SSE byte stream, up to ``[DONE]``."""
    buf = ""
    async for piece in chunks:
        buf += piece.decode("utf-8", "replace") if isinstance(piece, bytes) else piece
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            line = line.rstrip("\r")
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if isinstance(obj, dict):
                yield obj


async def events_from_chat_sse(
    chunks: AsyncIterable[bytes | str],
) -> AsyncIterator[Event]:
    """Canonical events of a chat stream; an error chunk raises ``EngineStreamError``."""
    calls: dict[int, dict[str, Any]] = {}
    finish: str | None = None
    usage: dict | None = None
    async for obj in sse_objects(chunks):
        err = obj.get("error")
        if err:
            msg = err.get("message") if isinstance(err, dict) else str(err)
            code = err.get("code") if isinstance(err, dict) else None
            raise EngineStreamError(msg or "generation failed", code=code)
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("x_yunshu"):
            yield Event(kind="timing", output=obj["x_yunshu"])
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            for tc in d.get("tool_calls") or []:
                acc = calls.setdefault(
                    tc.get("index", 0), {"id": None, "name": "", "arguments": ""}
                )
                f = tc.get("function") or {}
                if tc.get("id"):
                    acc["id"] = tc["id"]
                if f.get("name"):
                    acc["name"] = f["name"]
                acc["arguments"] += f.get("arguments") or ""
            if d.get("reasoning_content"):
                yield Event(kind="reasoning", text=d["reasoning_content"])
            if d.get("content"):
                yield Event(kind="text", text=d["content"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    for idx in sorted(calls):
        yield Event(kind="tool_call", tool=calls[idx])
    if usage:
        yield Event(kind="usage", output=usage)
    yield Event(kind="finish", text=finish or "stop")


def parse_arguments(raw: Any) -> dict:
    """A tool call's arguments as an object (the chat wire carries a JSON string)."""
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw or "{}")
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}
