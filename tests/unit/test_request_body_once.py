"""A request body is read from the wire once, however many layers inspect it, and every layer sees the same bytes."""

from __future__ import annotations

import asyncio
import json

import pytest

from yunshu_gateway.middleware.body import (
    BODY_KEY,
    BodyTooLarge,
    ClientDisconnected,
    read_body,
)
from yunshu_gateway.middleware.surrogate_guard import SurrogateGuardMiddleware
from yunshu_gateway.middleware.tool_reasoning import ToolReasoningMiddleware


def _wire(body: bytes, parts: int):
    size = max(1, len(body) // parts)
    chunks = [body[i : i + size] for i in range(0, len(body), size)]
    messages = [
        {"type": "http.request", "body": c, "more_body": i < len(chunks) - 1}
        for i, c in enumerate(chunks)
    ]
    reads = 0

    async def receive():
        nonlocal reads
        reads += 1
        if messages:
            return messages.pop(0)
        await asyncio.sleep(3600)  # nothing more until the client disconnects

    return receive, lambda: reads, len(chunks)


def _scope(path="/v1/chat/completions"):
    return {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [(b"content-type", b"application/json")],
    }


def test_128k_token_post_is_read_from_the_wire_once_through_the_chain():
    body = json.dumps(
        {"model": "m", "messages": [{"role": "user", "content": "w " * 131072}]}
    ).encode()
    receive, reads, n_chunks = _wire(body, 16)
    seen = {}

    async def app(scope, rcv, send):
        # a router-side read replays, never rereads
        got, rcv2 = await read_body(scope, rcv)
        seen["body"] = got
        seen["scope_body"] = scope[BODY_KEY]

    chain = SurrogateGuardMiddleware(ToolReasoningMiddleware(app))
    asyncio.run(chain(_scope(), receive, None))
    assert seen["body"] == body == seen["scope_body"]
    assert reads() == n_chunks  # every wire chunk exactly once, no extra receive calls


def test_downstream_receive_replays_the_body_once_then_defers_to_the_wire():
    async def go():
        receive, _, _ = _wire(b'{"a": 1}', 1)
        _, rcv = await read_body(_scope(), receive)
        first = await rcv()
        assert first == {
            "type": "http.request",
            "body": b'{"a": 1}',
            "more_body": False,
        }
        pending = asyncio.ensure_future(rcv())
        await asyncio.sleep(0.01)
        assert not pending.done()  # waits for the client like the real receive
        pending.cancel()

    asyncio.run(go())


def test_size_limit_and_disconnect():
    async def go():
        receive, _, _ = _wire(b"x" * 100, 10)
        with pytest.raises(BodyTooLarge) as big:
            await read_body(_scope(), receive, max_size=50)
        assert big.value.size > 50

        async def gone():
            return {"type": "http.disconnect"}

        with pytest.raises(ClientDisconnected):
            await read_body(_scope(), gone)

    asyncio.run(go())


def test_a_rewriting_layer_hands_its_own_bytes_on():
    body = json.dumps({"messages": [], "tools": []}).encode()
    receive, _, _ = _wire(body, 2)
    seen = {}

    async def app(scope, rcv, send):
        got, _ = await read_body(scope, rcv)
        seen["same_as_receive"] = (await rcv())["body"] == got

    asyncio.run(ToolReasoningMiddleware(app)(_scope(), receive, None))
    assert seen["same_as_receive"]
