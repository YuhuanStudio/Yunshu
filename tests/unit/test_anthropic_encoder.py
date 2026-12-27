"""AnthropicEncoder: block indices stay consecutive when a caller injects a whole block."""

from yunshu_gateway.wire.encoders.anthropic import (
    AnthropicBody,
    AnthropicEncoder,
    to_sse,
)
from yunshu_gateway.wire.events import Event, OutputState


def _enc():
    return AnthropicEncoder(
        message_id="msg_1", model="m", cache_split=lambda i, c: (i, 0, 0)
    )


def test_emit_block_closes_open_text_and_takes_the_next_index():
    enc = _enc()
    st = OutputState()
    out = enc.feed(Event("text", "hi", None, False, False, True, raw="hi"), st)
    assert [e["type"] for e in out] == ["content_block_start", "content_block_delta"]
    injected = enc.emit_block(
        {
            "type": "server_tool_use",
            "id": "srvtoolu_1",
            "name": "web_search",
            "input": {},
        }
    )
    assert [(e["type"], e["index"]) for e in injected] == [
        ("content_block_stop", 0),
        ("content_block_start", 1),
        ("content_block_stop", 1),
    ]
    assert enc.block_index == 2


def test_finish_without_output_opens_one_empty_text_block():
    enc = _enc()
    kinds = [e["type"] for e in enc.finish(OutputState())]
    assert kinds == [
        "message_start",
        "content_block_start",
        "content_block_stop",
        "message_delta",
    ]
    assert to_sse(enc.message_stop()).startswith("event: message_stop\ndata: ")


def test_resumption_max_tokens_reports_unavailable():
    enc = AnthropicEncoder(
        message_id="m", model="m", cache_split=lambda i, c: (i, 0, 0), resumption=True
    )
    st = OutputState()
    st.finish_reason = "length"
    delta = next(e for e in enc.finish(st) if e["type"] == "message_delta")
    assert delta["delta"]["stop_details"] == {
        "type": "max_tokens",
        "resumption": {"type": "unavailable"},
    }


def test_resumption_marks_only_cut_open_block():
    for enabled, finish_reason, expected in [
        (True, "length", True),
        (False, "length", False),
        (True, "stop", False),
    ]:
        enc = _enc()
        enc.resumption = enabled
        st = OutputState()
        enc.feed(Event("text", "hi", None, False, False, True, raw="hi"), st)
        st.finish_reason = finish_reason
        enc.feed(Event("end"), st)
        stop = next(e for e in enc.finish(st) if e["type"] == "content_block_stop")
        assert stop.get("incomplete", False) is expected


def test_sdk_accumulator_moves_cut_block_to_incomplete_content(monkeypatch):
    import sys
    from pathlib import Path

    import pytest

    sdk = Path("/tmp/codex117-sdk")
    if not (sdk / "anthropic/lib/streaming/_beta_messages.py").is_file():
        pytest.skip("Anthropic 2.25.0 SDK is not installed at /tmp/codex117-sdk")
    monkeypatch.syspath_prepend(str(sdk))
    if "anthropic" in sys.modules:
        pytest.skip("another Anthropic SDK was already imported")
    from anthropic.lib.streaming._beta_messages import accumulate_event
    from httpx2 import Headers

    enc = _enc()
    enc.resumption = True
    st = OutputState()
    events = [enc.message_start()]
    events += enc.feed(Event("text", "cut", None, False, False, True, raw="cut"), st)
    st.finish_reason = "length"
    events += enc.feed(Event("end"), st)
    events += enc.finish(st)
    snapshot = None
    buffers = {}
    for event in events:
        snapshot = accumulate_event(
            event=event,
            current_snapshot=snapshot,
            json_bufs=buffers,
            request_headers=Headers(),
        )
    assert snapshot.content == []
    assert snapshot.incomplete_content[0].text == "cut"


async def test_document_replay_places_stop_details_in_delta():
    import json

    from yunshu_gateway.anthropic_documents import replay

    body = {
        "type": "message",
        "content": [{"type": "text", "text": "cited", "citations": []}],
        "stop_reason": "max_tokens",
        "stop_details": {"type": "max_tokens", "resumption": {"type": "unavailable"}},
        "usage": {"output_tokens": 1},
    }
    events = [json.loads(chunk.split("data: ", 1)[1]) async for chunk in replay(body)]
    assert events[0]["message"]["stop_details"] is None
    assert events[-2]["delta"]["stop_details"] == body["stop_details"]


def test_reasoning_after_text_preserves_each_block_and_its_index():
    enc = _enc()
    st = OutputState()
    events = [enc.message_start()]
    for kind, text in [
        ("text", "before"),
        ("reasoning", "private"),
        ("text", "after"),
        ("reasoning", "again"),
    ]:
        events += enc.feed(Event(kind, text, raw=text), st)
    events += enc.finish(st)
    starts = [e for e in events if e["type"] == "content_block_start"]
    assert [(e["index"], e["content_block"]["type"]) for e in starts] == [
        (0, "text"),
        (1, "thinking"),
        (2, "text"),
        (3, "thinking"),
    ]
    assert [e["index"] for e in events if e["type"] == "content_block_stop"] == [
        0,
        1,
        2,
        3,
    ]
    body = AnthropicBody()
    for event in events:
        body.add(event)
    assert body.content() == [
        {"type": "text", "text": "before"},
        {"type": "thinking", "thinking": "private", "signature": ""},
        {"type": "text", "text": "after"},
        {"type": "thinking", "thinking": "again", "signature": ""},
    ]
