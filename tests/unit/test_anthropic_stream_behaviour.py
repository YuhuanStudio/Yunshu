"""Anthropic streaming behaviour, driven through the real stream function with a scripted engine.

These replace source-text checks of the old nested converter (a flush guard's indent, a missing
`break`, the absence of an `enable_thinking` gate): each now asserts the wire behaviour itself.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from yunshu_engine.request import RequestOutput
from yunshu_gateway.routers import anthropic
from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest

_CALL = '{"name": "%s", "arguments": {}}'


def _events(chunks):
    out = []
    for c in chunks:
        c = c.decode() if isinstance(c, bytes) else c
        for block in c.split("\n\n"):
            if block.startswith("event: "):
                head, data = block.split("\ndata: ", 1)
                out.append((head[7:], json.loads(data)))
    return out


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    monkeypatch.setattr(
        anthropic, "_record_metrics", lambda *a, **k: None
    )  # a bare assignment leaked to later tests (11-24 metrics flake)


def _run(outputs, *, tools=True, streamer=None, monkeypatch=None):
    class Engine:
        _tokenizer = None
        tokenizer = None

        async def generate_stream(self, **kwargs):
            for kw in outputs:
                yield RequestOutput(request_id="t", prompt_tokens=3, **kw)

    if streamer is not None:
        monkeypatch.setattr(anthropic, "ToolCallStreamer", streamer)
    req = AnthropicMessagesRequest(
        model="m",
        max_tokens=64,
        messages=[{"role": "user", "content": "q"}],
        stream=True,
        tools=[{"name": "f", "description": "d", "input_schema": {"type": "object"}}]
        if tools
        else None,
    )

    async def collect():
        return [
            c async for c in anthropic._stream_anthropic(Engine(), [], req, None, None)
        ]

    return _events(asyncio.run(collect()))


def _tool_names(events):
    return [
        e["content_block"]["name"]
        for k, e in events
        if k == "content_block_start" and e["content_block"]["type"] == "tool_use"
    ]


def _stop_reason(events):
    return next(e["delta"]["stop_reason"] for k, e in events if k == "message_delta")


def test_one_token_with_two_tool_calls_emits_both():
    """A single token can carry several complete calls; none may be dropped after the first."""
    token = "".join(f"<tool_call>{_CALL % n}</tool_call>" for n in ("f", "f"))
    events = _run(
        [
            dict(new_text=token, completion_tokens=1),
            dict(finish_reason="stop", finished=True, completion_tokens=1),
        ]
    )
    assert _tool_names(events) == ["f", "f"]
    assert _stop_reason(events) == "tool_use"


class _HoldAllStreamer:
    """Buffer-all format (Mistral, Qwen, GLM block form): nothing until flush()."""

    def __init__(self, *a, **k):
        pass

    def process_token(self, text):
        return []

    lost_call = False
    broken_call = False
    not_delivered: tuple = ()
    delivered_call = True

    def flush(self, *, cut=False):
        call = SimpleNamespace(id="c", name="held", arguments='{"x": 1}')
        return [
            SimpleNamespace(
                text="", tool_call_start=None, tool_call_args_delta=None, tool_call=call
            )
        ]


def test_calls_held_by_the_streamer_are_emitted_at_flush_once(monkeypatch):
    events = _run(
        [
            dict(new_text="<tool_call>...", completion_tokens=1),
            dict(finish_reason="length", finished=True, completion_tokens=1),
        ],
        streamer=_HoldAllStreamer,
        monkeypatch=monkeypatch,
    )
    assert _tool_names(events) == ["held"]
    # a complete call is delivered; the cut is still reported (R2-API A1)
    assert _stop_reason(events) == "max_tokens"
    kinds = [k for k, _ in events]
    assert kinds.index("message_delta") > max(
        i for i, k in enumerate(kinds) if k == "content_block_stop"
    )


@pytest.mark.parametrize("enable_thinking", [None])
def test_reasoning_state_routes_to_a_thinking_block_without_enable_thinking(
    enable_thinking,
):
    events = _run(
        [
            dict(new_text="hmm", current_state="reasoning", completion_tokens=1),
            dict(new_text="ok", completion_tokens=2),
            dict(finish_reason="stop", finished=True, completion_tokens=2),
        ],
        tools=False,
    )
    deltas = [e["delta"]["type"] for k, e in events if k == "content_block_delta"]
    assert deltas == ["thinking_delta", "text_delta"]
