"""A silent Messages stream sends real ``ping`` events, not only comments (B-071)."""

from __future__ import annotations

import asyncio
import functools

import pytest

from tests.support.wire_harness import Script, install
from yunshu_gateway.streaming import anthropic_ping, with_sse_keepalive


async def test_the_periodic_keepalive_of_messages_is_a_ping_event():
    async def slow():
        await asyncio.sleep(0.06)
        yield "data: x\n\n"

    got = [
        c
        async for c in with_sse_keepalive(
            slow(), interval=0.02, keepalive=anthropic_ping
        )
    ]
    assert got[-1] == "data: x\n\n"
    assert anthropic_ping() in got[1:-1]


def test_both_messages_streams_use_it():
    import inspect

    from yunshu_gateway.routers import anthropic
    from yunshu_gateway.server_tools import anthropic_loop

    for module in (anthropic, anthropic_loop):
        assert "keepalive=anthropic_ping" in inspect.getsource(module)


def test_the_anthropic_sdk_reads_a_stream_that_holds_pings(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    from yunshu_gateway.routers import anthropic as route

    monkeypatch.setattr(
        route,
        "with_sse_keepalive",
        functools.partial(with_sse_keepalive, interval=0.02),
    )
    client, _ = install(monkeypatch, Script(pieces=["Hel", "lo"], delay=0.08))
    raw = client.post(
        "/v1/messages",
        json={
            "model": "scripted",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    ).text
    assert "event: ping" in raw  # the slow script did make the stream silent
    sdk = anthropic.Anthropic(
        base_url="http://testserver", api_key="x", http_client=client, max_retries=0
    )
    with sdk.messages.stream(
        model="scripted", max_tokens=16, messages=[{"role": "user", "content": "hi"}]
    ) as stream:
        message = stream.get_final_message()
    assert message.content[0].text == "Hello" and message.stop_reason == "end_turn"
