"""the Responses streaming path leaked tool-call markup into output_text.delta.

Every non-reasoning token was emitted verbatim as a response.output_text.delta, so raw
<tool_call>…</tool_call> / ChatML markup appeared as visible assistant text in the stream,
while only the terminal .done carried the markup-stripped text. The chat router already
routes streamed tokens through a ToolCallStreamer; the Responses streaming generator now
does the same — emitting only the clean-text chunks as deltas and surfacing tool calls as
function_call items at end-of-stream.
"""

from __future__ import annotations

import json

import pytest

from yunshu_engine.tool_call_streamer import ToolCallStreamer
from yunshu_gateway.wire.parsers.responses import ResponsesRequest


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    from yunshu_gateway.routers import responses

    monkeypatch.setattr(
        responses, "_record_metrics", lambda *a, **k: None
    )  # a bare assignment leaked to later tests (11-24 metrics flake)


def _stream_events(outputs, *, tools=False):
    import asyncio
    import json

    from yunshu_engine.request import RequestOutput
    from yunshu_gateway.routers import responses

    class _Engine:
        _tokenizer = None
        tokenizer = None

        async def generate_stream(self, **kwargs):
            for kw in outputs:
                yield RequestOutput(request_id="t", prompt_tokens=3, **kw)

    req = ResponsesRequest(
        model="m",
        input="q",
        stream=True,
        tools=[{"type": "function", "name": "f", "parameters": {"type": "object"}}]
        if tools
        else None,
    )

    async def collect():
        return [
            c.decode() if isinstance(c, bytes) else c
            async for c in responses._stream_response(
                _Engine(), req, [], "resp-x", None
            )
        ]

    events = []
    for chunk in asyncio.run(collect()):
        for block in chunk.split("\n\n"):
            if block.startswith("event: "):
                head, data = block.split("\ndata: ", 1)
                events.append((head[7:], json.loads(data)))
    return events


def test_responses_streaming_routes_text_through_tool_streamer():
    """Tool-call markup never reaches response.output_text.delta; the call is its own item."""
    call = '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>'
    events = _stream_events(
        [
            dict(new_text="Sure. <tool_", completion_tokens=1),
            dict(new_text=call[len("<tool_") :], completion_tokens=2),
            dict(finish_reason="stop", finished=True, completion_tokens=2),
        ],
        tools=True,
    )
    deltas = "".join(e["delta"] for k, e in events if k == "response.output_text.delta")
    assert deltas == "Sure. "
    types = [e["item"]["type"] for k, e in events if k == "response.output_item.added"]
    assert "function_call" in types


def test_tool_streamer_holds_back_markup_from_text():
    """Mechanism check: feeding tool-call markup yields NO markup in the .text chunks."""
    streamer = ToolCallStreamer()
    markup = (
        '<tool_call>{"name": "get_weather", "arguments": {"city": "SF"}}</tool_call>'
    )
    emitted_text = []
    saw_tool = False
    # feed char-by-char to simulate token streaming
    for ch in markup:
        for so in streamer.process_token(ch):
            if so.text:
                emitted_text.append(so.text)
            if so.tool_call is not None or so.tool_call_start is not None:
                saw_tool = True
    for so in streamer.flush():
        if so.text:
            emitted_text.append(so.text)
        if so.tool_call is not None:
            saw_tool = True
    joined = "".join(emitted_text)
    assert "<tool_call>" not in joined
    assert "get_weather" not in joined
    assert saw_tool, "the tool call should be surfaced structurally, not as text"


def test_tool_streamer_passes_plain_text_through():
    streamer = ToolCallStreamer()
    out = []
    for ch in "Hello, world!":
        for so in streamer.process_token(ch):
            if so.text:
                out.append(so.text)
    for so in streamer.flush():
        if so.text:
            out.append(so.text)
    assert "".join(out) == "Hello, world!"


def test_streamed_function_call_added_event_carries_name_and_arguments():
    """The stream's output_item.added for a function_call reads name/arguments from the parsed call dict;
    a getattr on the dict yields empty defaults and only the stream path broke."""
    call = '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>'
    events = _stream_events(
        [
            dict(new_text=call, completion_tokens=2),
            dict(finish_reason="stop", finished=True, completion_tokens=2),
        ],
        tools=True,
    )
    added = [
        e["item"]
        for k, e in events
        if k == "response.output_item.added" and e["item"]["type"] == "function_call"
    ]
    assert len(added) == 1
    assert added[0]["name"] == "f"
    assert added[0]["call_id"]
    # added opens the item empty; the deltas and .done carry the arguments
    assert added[0]["arguments"] == ""
    deltas = [
        e["delta"] for k, e in events if k == "response.function_call_arguments.delta"
    ]
    done = [e for k, e in events if k == "response.function_call_arguments.done"]
    assert "".join(deltas) == done[0]["arguments"]
    assert json.loads(done[0]["arguments"]) == {"x": 1}
