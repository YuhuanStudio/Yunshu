"""Gateway SSE must emit a tool_call_start (id+name) for a single-shot tool_call.

For GLM-4.x the name is bare text, so the streamer never emits a `tool_call_start`, only one
complete `tool_call`. The chat SSE must synthesize the start chunk (id + function.name) before the
arguments delta: an OpenAI-compatible streaming client keys the first delta of a tool-call index
on id + name and drops a call without them.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from yunshu_engine.request import RequestOutput
from yunshu_gateway.routers import chat
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest


class _OneShotStreamer:
    """Streams nothing until flush, then one complete call (no start event)."""

    def __init__(self, *a, **k):
        pass

    def process_token(self, text):
        return []

    lost_call = False
    broken_call = False
    not_delivered: tuple = ()
    delivered_call = True

    def flush(self, *, cut=False):
        call = SimpleNamespace(id="call_1", name="f", arguments='{"x": 1}')
        return [
            SimpleNamespace(
                text="", tool_call_start=None, tool_call_args_delta=None, tool_call=call
            )
        ]


class _Engine:
    _tokenizer = None

    async def generate_stream(self, **kwargs):
        yield RequestOutput(
            request_id="t", new_text="x", prompt_tokens=1, completion_tokens=1
        )
        yield RequestOutput(
            request_id="t",
            finish_reason="stop",
            finished=True,
            prompt_tokens=1,
            completion_tokens=1,
        )


def test_start_chunk_synthesized_before_args_for_single_shot_tool_call(monkeypatch):
    monkeypatch.setattr(chat, "ToolCallStreamer", _OneShotStreamer)
    monkeypatch.setattr(chat, "_record_metrics", lambda *a: None)
    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "q"}],
        stream=True,
        tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}],
    )

    async def collect():
        return [
            c.decode()
            async for c in chat._stream_vlm_response(_Engine(), [], req, "cid", None)
        ]

    deltas = []
    for chunk in asyncio.run(collect()):
        if chunk.startswith("data: {"):
            for ch in json.loads(chunk[6:]).get("choices", []):
                deltas.append(ch["delta"])
    calls = [c for d in deltas for c in d.get("tool_calls", [])]
    assert calls[0]["id"] == "call_1" and calls[0]["function"]["name"] == "f"
    assert (
        "arguments" not in calls[0]["function"] or not calls[0]["function"]["arguments"]
    )
    assert calls[1]["function"]["arguments"] == '{"x": 1}'
