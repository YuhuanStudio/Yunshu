"""A keep-alive event never overtakes an event already numbered (H38 D)."""

from __future__ import annotations

import asyncio

from yunshu_gateway import streaming


class _Request:
    scope: dict = {}


async def test_the_keepalive_waits_for_the_queued_event(monkeypatch):
    number = 0

    def take() -> str:
        nonlocal number
        number += 1
        return f"{number}\n"

    async def slow_check(request):
        await asyncio.sleep(0.05)  # the next event is made meanwhile
        return False

    async def events():
        for _ in range(4):
            await asyncio.sleep(0.03)
            yield take()

    monkeypatch.setattr(streaming, "client_disconnected", slow_check)
    got = [
        chunk
        async for chunk in streaming.with_sse_keepalive(
            events(), http_request=_Request(), interval=0.01, keepalive=take
        )
    ]
    seqs = [int(c) for c in got if not c.startswith(":")]
    assert seqs == sorted(seqs), seqs
