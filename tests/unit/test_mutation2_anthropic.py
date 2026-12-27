"""Kill tests for surviving mutants in wire/encoders/anthropic.py (scratch, mutation triage)."""

from types import SimpleNamespace

from yunshu_gateway.wire.encoders.anthropic import AnthropicBody, AnthropicEncoder
from yunshu_gateway.wire.events import Event, OutputState


def _enc(split=lambda i, c: (i, 0, 0)):
    return AnthropicEncoder(message_id="msg_1", model="m", cache_split=split)


def _usage(events):
    (md,) = [e for e in events if e["type"] == "message_delta"]
    return md["usage"]


def test_fresh_encoder_running_totals_start_at_zero():
    # the router reads input/output/reasoning totals for metrics even when no event was fed
    enc = _enc()
    assert (enc.output_tokens, enc.reasoning_tokens, enc.cached_tokens) == (0, 0, 0)


def test_finish_without_any_event_reports_no_cache_read():
    enc = _enc(split=lambda i, c: (i, 0, c))
    usage = _usage(enc.finish(OutputState()))
    assert usage["cache_read_input_tokens"] == 0
    assert usage["input_tokens"] == 0


def test_empty_tool_arguments_stream_as_empty_object():
    for args in ("", None):
        enc = _enc()
        out = enc.feed(
            Event("tool_call", tool=SimpleNamespace(name="f", arguments=args)),
            OutputState(),
        )
        deltas = [
            e["delta"]["partial_json"]
            for e in out
            if e["type"] == "content_block_delta"
        ]
        assert deltas == ["{}"]


def test_emit_block_without_deltas_is_start_then_stop():
    enc = _enc()
    out = enc.emit_block(
        {"type": "server_tool_use", "id": "x", "name": "n", "input": {}}
    )
    assert [e["type"] for e in out] == ["content_block_start", "content_block_stop"]


def test_emit_block_closes_open_thinking_block_first():
    enc, st = _enc(), OutputState()
    enc.feed(Event("reasoning", "hm", None, False, raw="hm"), st)
    out = enc.emit_block(
        {"type": "server_tool_use", "id": "x", "name": "n", "input": {}}
    )
    assert [(e["type"], e["index"]) for e in out] == [
        ("content_block_stop", 0),
        ("content_block_start", 1),
        ("content_block_stop", 1),
    ]


def test_prompt_tokens_are_sticky_once_known():
    enc, st = _enc(split=lambda i, c: (i, 0, 0)), OutputState()
    st.prompt_tokens = 5
    enc.feed(Event("start"), st)  # message_start: prompt known as 5
    st.prompt_tokens = 7
    enc.feed(Event("text", "a", None, False, False, True, raw="a"), st)
    usage = _usage(enc.finish(st))
    assert usage["input_tokens"] == 5


def test_text_after_reasoning_opens_a_new_block_then_keeps_its_index():
    enc, st = _enc(), OutputState()
    enc.feed(
        Event("text", "a", None, False, False, True, raw="a"), st
    )  # text block at 0
    enc.feed(Event("reasoning", "r", None, False, raw="r"), st)
    out = enc.feed(Event("text", "b", None, False, False, True, raw="b"), st)
    # The preceding text and reasoning own blocks 0 and 1. Reusing index 0
    # overwrites the first text block in the non-stream Messages accumulator.
    assert [(e["type"], e["index"]) for e in out] == [
        ("content_block_stop", 1),
        ("content_block_start", 2),
        ("content_block_delta", 2),
    ]
    out = enc.feed(Event("text", "c", raw="c"), st)
    assert [(e["type"], e["index"]) for e in out] == [("content_block_delta", 2)]


def test_placeholder_thinking_block_is_prepended_when_model_was_silent():
    body = AnthropicBody(thinking_placeholder=True)
    body.add(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        }
    )
    body.add(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "hi"},
        }
    )
    assert [b["type"] for b in body.content()] == ["thinking", "text"]


def test_placeholder_not_added_when_thinking_exists():
    body = AnthropicBody(thinking_placeholder=True)
    body.add(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        }
    )
    body.add(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "hm"},
        }
    )
    assert [b["type"] for b in body.content()] == ["thinking"]


def test_logprobs_ride_on_the_first_text_block_not_a_thinking_block():
    body = AnthropicBody()
    body.add(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        }
    )
    body.add(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "hm"},
        }
    )
    body.add(
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        }
    )
    body.add(
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "hi"},
        }
    )
    body.logprobs = [{"token": "hi"}]
    blocks = {b["type"]: b for b in body.content()}
    assert blocks["text"]["logprobs"] == [{"token": "hi"}]
    assert "logprobs" not in blocks["thinking"]
