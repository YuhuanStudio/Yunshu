"""Gateway audit rows 4, 6, 7: json_schema validation sees the whole streamed text, live background
streams are never evicted, a cancelled/4xx background run stores the real terminal state."""

import asyncio
import time

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from yunshu_gateway.routers import responses


def test_schema_stream_text_is_not_truncated():
    """One buffer cap, in the pipeline: past 1 MB the text keeps its tail, unless the whole text
    is needed for final json_schema validation."""
    from types import SimpleNamespace

    from yunshu_gateway.wire.events import MAX_TEXT_BUFFER, TRUNCATE_KEEP
    from yunshu_gateway.wire.pipeline import OutputEvents

    big = "x" * (MAX_TEXT_BUFFER + 10)

    async def stream():
        yield SimpleNamespace(
            token_text=big,
            finish_reason="stop",
            prompt_tokens=1,
            completion_tokens=1,
            reasoning_tokens=0,
            cached_tokens=0,
            current_state=None,
            error=None,
            logprobs=None,
        )

    async def drain(keep_all):
        ev = OutputEvents(stream(), keep_all_text=keep_all)
        async for _ in ev:
            pass
        return ev.state.text

    assert asyncio.run(drain(True)) == big
    assert len(asyncio.run(drain(False))) == TRUNCATE_KEEP


def test_live_bg_stream_not_evicted():
    responses._BG_STREAMS.clear()
    live = responses._BgStream("o")
    responses._register_bg_stream("live", live)
    for i in range(responses._BG_STREAMS_MAX + 5):
        b = responses._BgStream("o")
        b.done = True
        responses._register_bg_stream(f"d{i}", b)
    assert "live" in responses._BG_STREAMS
    assert len(responses._BG_STREAMS) <= responses._BG_STREAMS_MAX
    responses._BG_STREAMS.clear()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    from yunshu_gateway.main import create_app
    from yunshu_gateway.security import key_store

    key_store.configure(tmp_path / "keys.json")
    yield TestClient(create_app(), raise_server_exceptions=False)
    key_store._store = None


def _poll(c, rid):
    for _ in range(200):
        j = c.get(f"/v1/responses/{rid}").json()
        if j.get("status") not in ("queued", "in_progress"):
            return j
        time.sleep(0.02)
    return j


def test_bg_cancelled_task_marks_failed(client, monkeypatch):
    async def boom(req, request):
        raise asyncio.CancelledError

    monkeypatch.setattr(responses, "create_response", boom)
    with client as c:
        rid = c.post(
            "/v1/responses", json={"model": "m", "input": "hi", "background": True}
        ).json()["id"]
        assert _poll(c, rid)["status"] == "failed"


def test_bg_4xx_keeps_real_error(client, monkeypatch):
    async def bad(req, request):
        return JSONResponse(
            {
                "error": {
                    "message": "prompt too long",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
            status_code=400,
        )

    monkeypatch.setattr(responses, "create_response", bad)
    with client as c:
        rid = c.post(
            "/v1/responses", json={"model": "m", "input": "hi", "background": True}
        ).json()["id"]
        j = _poll(c, rid)
        assert j["status"] == "failed"
        assert j["error"]["message"] == "prompt too long"
