"""Two concurrent requests that carry the same client X-Request-Id do not collide.

The id is the client's, so it can repeat (a retry while the first attempt still runs). Each request keeps its
own live record (the active count and queue depth are by request, not by id), and cancelling by that id stops
every generation that carries it, not a random one while the other runs on."""

from __future__ import annotations

import asyncio

import httpx

from tests.support.wire_harness import Script, install
from yunshu_engine.request_tracker import get_request_tracker
from yunshu_gateway import x_yunshu

SLOW = Script(pieces=["w "] * 40, delay=0.05)  # 2 s
BODY = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 40}


async def _two_in_flight(app, rid="dup-1"):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        hdr = {"X-Request-Id": rid}
        a = asyncio.create_task(c.post("/v1/chat/completions", json=BODY, headers=hdr))
        b = asyncio.create_task(c.post("/v1/chat/completions", json=BODY, headers=hdr))
        for _ in range(100):
            await asyncio.sleep(0.02)
            if len(get_request_tracker().list_active()) >= 2:
                break
        yield c, a, b


def test_both_requests_stay_live_while_the_id_repeats(monkeypatch):
    client, _eng = install(monkeypatch, SLOW)

    async def run():
        async for _c, a, b in _two_in_flight(client.app):
            live = [i for i in x_yunshu.registry.active() if i.request_id == "dup-1"]
            seen = len(live)
            tracked = len(get_request_tracker().list_active())
            ra, rb = await asyncio.gather(a, b)
            return seen, tracked, ra, rb

    seen, tracked, ra, rb = asyncio.run(run())
    assert tracked == 2
    assert seen == 2, "the second request replaced the first one's live record"
    assert ra.status_code == rb.status_code == 200
    assert ra.headers["x-request-id"] == rb.headers["x-request-id"] == "dup-1"
    assert x_yunshu.registry.active() == [], "a finished request left a live record"


def test_cancel_by_the_repeated_id_stops_both(monkeypatch):
    client, eng = install(monkeypatch, SLOW)

    async def run():
        async for c, a, b in _two_in_flight(client.app):
            r = await c.post("/v1/cancel", json={"request_id": "dup-1"})
            await asyncio.gather(a, b)
            return r

    r = asyncio.run(run())
    assert r.status_code == 200
    assert eng.cancelled + eng.stopped_early == 2, "one duplicate ran to completion"
