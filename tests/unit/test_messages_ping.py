"""A silent Messages stream sends real ``ping`` events, not only comments (B-071)."""

from __future__ import annotations

import asyncio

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
