"""Background-stream memory bounds: a per-stream frame cap and a live-stream cap."""

from __future__ import annotations

import asyncio
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway import stored_responses
from yunshu_gateway.routers import responses


def _frame(seq: int) -> str:
    return f"data: {json.dumps({'sequence_number': seq})}\n\n"


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


async def _drain(bg, after=None):
    return [raw async for raw in bg.follow(after)]


def test_frame_cap_drops_oldest_and_flags_gap(monkeypatch):
    monkeypatch.setenv("YUNSHU_BG_STREAM_MAX_FRAMES", "3")
    bg = responses._BgStream("o")

    async def go():
        for i in range(1, 8):
            await bg.push(_frame(i))
        await bg.finish()
        return await _drain(bg, after=4)

    got = _run(go())
    assert len(bg.frames) == 3
    assert [s for s, _ in bg.frames] == [5, 6, 7]
    assert bg.gap_after(2) and bg.gap_after(None)
    assert not bg.gap_after(4)
    assert [json.loads(r[5:])["sequence_number"] for r in got] == [5, 6, 7]


def test_reconnect_older_than_oldest_kept_frame_is_a_clear_error(monkeypatch):
    monkeypatch.setenv("YUNSHU_BG_STREAM_MAX_FRAMES", "2")
    stored_responses.clear_stored_responses()
    bg = responses._BgStream("o")

    async def go():
        for i in range(1, 6):
            await bg.push(_frame(i))
        await bg.finish()

    _run(go())
    responses._BG_STREAMS["resp-x"] = bg
    try:
        monkeypatch.setattr(
            stored_responses,
            "get_stored_response",
            lambda rid: {"id": rid, "_owner": "o"},
        )
        monkeypatch.setattr(stored_responses, "owns_stored", lambda req, p: True)
        app = FastAPI()
        app.state.registry = registry()
        app.include_router(responses.router, prefix="/v1")
        c = TestClient(app)
        r = c.get(
            "/v1/responses/resp-x", params={"stream": "true", "starting_after": 1}
        )
        assert r.status_code == 410
        assert r.json()["error"]["code"] == "stream_frames_dropped"
        ok = c.get(
            "/v1/responses/resp-x", params={"stream": "true", "starting_after": 4}
        )
        assert ok.status_code == 200
    finally:
        responses._BG_STREAMS.pop("resp-x", None)


def test_live_stream_cap_refuses_with_429(monkeypatch):
    monkeypatch.setenv("YUNSHU_BG_STREAMS_MAX_LIVE", "2")
    responses._BG_STREAMS.clear()
    responses._BG_STREAMS["a"] = responses._BgStream("o")
    responses._BG_STREAMS["b"] = responses._BgStream("o")
    done = responses._BgStream("o")
    done.done = True
    responses._BG_STREAMS["c"] = done
    assert responses._bg_live_count() == 2
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(responses.router, prefix="/v1")
    c = TestClient(app)
    try:
        r = c.post(
            "/v1/responses",
            json={"model": "m", "input": "hi", "background": True, "stream": True},
        )
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "rate_limit_exceeded"
        assert len(responses._BG_STREAMS) == 3  # nothing registered
    finally:
        responses._BG_STREAMS.clear()
