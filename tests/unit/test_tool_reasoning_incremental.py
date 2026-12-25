"""The tool-reasoning cache folds a streamed response chunk by chunk, not in one pass at the end."""

import asyncio
import json

import pytest

from yunshu_engine.sse_frames import SSEFramer
from yunshu_gateway.middleware import tool_reasoning as tr


def _chat_stream(n):
    def ev(delta, finish=None):
        return (
            b"data: "
            + json.dumps(
                {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            ).encode()
            + b"\n\n"
        )

    yield ev(
        {
            "reasoning_content": "think ",
            "tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "f", "arguments": ""}}
            ],
        }
    )
    for _i in range(n):
        yield ev({"tool_calls": [{"index": 0, "function": {"arguments": "1"}}]})
    yield ev({}, "tool_calls")
    yield b"data: [DONE]\n\n"


def _drive(n):
    async def run():
        mw = tr.ToolReasoningMiddleware(None)
        remembered = []
        mw.cache.remember = lambda body, m, r, caller, memo: remembered.append((m, r))
        chunks = list(_chat_stream(n))

        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            for i, c in enumerate(chunks):
                await send(
                    {
                        "type": "http.response.body",
                        "body": c,
                        "more_body": i < len(chunks) - 1,
                    }
                )

        async def receive():
            return {
                "type": "http.request",
                "body": json.dumps(
                    {
                        "stream": True,
                        "tools": [{"type": "function"}],
                        "messages": [{"role": "user", "content": "q"}],
                    }
                ).encode(),
                "more_body": False,
            }

        async def send(ev):
            pass

        mw.app = app
        await mw(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": [],
            },
            receive,
            send,
        )
        return remembered, sum(map(len, chunks)), max(map(len, chunks))

    return asyncio.run(run())


@pytest.mark.parametrize("n", [50, 200, 800])
def test_no_whole_response_feed_at_the_end(monkeypatch, n):
    fed = []
    real = SSEFramer.feed

    def feed(self, chunk):
        fed.append(len(chunk))
        return real(self, chunk)

    monkeypatch.setattr(SSEFramer, "feed", feed)
    remembered, total, biggest = _drive(n)
    assert len(remembered) == 1
    m, reasoning = remembered[0]
    assert m["tool_calls"][0]["function"][
        "arguments"
    ] == "1" * n and reasoning.startswith("think")
    # the old end-of-stream fold fed the whole response (`total` bytes) at once
    assert max(fed) <= biggest + 2
    assert sum(fed) <= total + 2
