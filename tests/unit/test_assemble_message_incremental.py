"""assemble_message frames each chunk as it arrives (no whole-stream concatenation, no one-shot feed)."""

import json

import pytest

from yunshu_engine.sse_frames import SSEFramer
from yunshu_gateway.server_tools import anthropic_loop


def _ev(name, obj):
    return b"event: " + name.encode() + b"\ndata: " + json.dumps(obj).encode() + b"\n\n"


def _stream(n):
    yield _ev(
        "message_start",
        {
            "type": "message_start",
            "message": {"id": "m", "role": "assistant", "usage": {"input_tokens": 1}},
        },
    )
    yield _ev(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    )
    for _ in range(n):
        yield _ev(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ab"},
            },
        )
    yield _ev("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield _ev(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": n},
        },
    )
    yield _ev("message_stop", {"type": "message_stop"})


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [100, 400, 1600])
async def test_each_chunk_is_framed_on_arrival(monkeypatch, n):
    fed = []
    real = SSEFramer.feed

    def feed(self, chunk):
        fed.append(len(chunk))
        return real(self, chunk)

    monkeypatch.setattr(SSEFramer, "feed", feed)
    chunks = list(_stream(n))

    async def events():
        for c in chunks:
            yield c

    msg = await anthropic_loop.assemble_message(events())
    assert msg["content"][0]["text"] == "ab" * n and msg["usage"]["output_tokens"] == n
    # old: one feed of everything
    assert max(fed) == max(map(len, chunks)) and sum(fed) == sum(map(len, chunks))


@pytest.mark.asyncio
async def test_events_split_across_chunks_fold_the_same():
    data = b"".join(_stream(30))

    async def events():
        for i in range(0, len(data), 7):
            yield data[i : i + 7]

    msg = await anthropic_loop.assemble_message(events())
    assert msg["content"][0]["text"] == "ab" * 30
