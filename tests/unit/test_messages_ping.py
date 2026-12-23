"""A silent Messages stream sends real ``ping`` events, not only comments (B-071)."""

from __future__ import annotations

import asyncio
import functools

import pytest

from tests.support.server_tools_helpers import FakeSearch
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


@pytest.mark.parametrize("tools", [None, "web_search"])
def test_both_messages_streams_ping_while_the_engine_is_silent(monkeypatch, tools):
    """The plain route and the server-tool loop."""
    from yunshu_gateway import streaming
    from yunshu_gateway.routers import anthropic as route
    from yunshu_gateway.server_tools import search

    fast = functools.partial(with_sse_keepalive, interval=0.02)
    monkeypatch.setattr(route, "with_sse_keepalive", fast)
    monkeypatch.setattr(streaming, "with_sse_keepalive", fast)  # the loop's rounds
    search.set_provider_for_tests(FakeSearch())
    client, _ = install(monkeypatch, Script(pieces=["Hel", "lo"], delay=0.08))
    body = {
        "model": "scripted",
        "max_tokens": 16,
        "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
    }
    if tools:
        body["tools"] = [{"type": "web_search_20250305", "name": "web_search"}]
    try:
        raw = client.post("/v1/messages", json=body).text
    finally:
        search.set_provider_for_tests(None)
    assert "event: ping" in raw and "message_stop" in raw, raw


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
