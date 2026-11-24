"""AnthropicEncoder: block indices stay consecutive when a caller injects a whole block."""

from yunshu_gateway.wire.encoders.anthropic import AnthropicEncoder, to_sse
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
