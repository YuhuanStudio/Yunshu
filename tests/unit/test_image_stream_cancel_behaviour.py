"""POST /v1/images/generations/stream: a cancelled generation ends with a 'cancelled' event and the SSE [DONE]
terminator (the cancel path once returned without [DONE], so a strict SSE client hung until the socket closed)."""

from __future__ import annotations

import base64
import json
import threading

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine.image_engine import ImageGenEngine
from yunshu_gateway.main import create_app

PNG = base64.b64encode(b"png").decode()


class _Tracker:
    def __init__(self):
        self.events = []

    def register(self, rid, model):
        ev = threading.Event()
        self.events.append(ev)
        return type("G", (), {"cancel_event": ev})()

    def unregister(self, rid):
        pass

    def cancel(self, rid):
        return False


def _frames(resp):
    return [ln[6:] for ln in resp.text.splitlines() if ln.startswith("data: ")]


@pytest.fixture
def client_for(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    import yunshu_engine.request_tracker as rt

    tracker = _Tracker()
    monkeypatch.setattr(rt, "get_request_tracker", lambda: tracker)

    def make(cancel_at_step):
        eng = ImageGenEngine("/models/test-image")
        eng._transformer = object()

        async def stream(**kw):
            for step in (1, 2, 3):
                if step == cancel_at_step:
                    tracker.events[0].set()  # POST /v1/cancel lands mid-generation
                if step == 3:
                    yield {"step": 3, "image": b"png", "is_final": True}
                else:
                    yield {
                        "step": step,
                        "total_steps": 3,
                        "progress": step / 3,
                        "is_final": False,
                    }

        monkeypatch.setattr(eng, "generate_image_stream", stream)
        monkeypatch.setattr(registry(), "engine", eng)
        monkeypatch.setattr(registry(), "model_manager", None)
        return TestClient(create_app())

    return make


def test_cancelled_stream_ends_with_cancelled_then_done(client_for):
    r = client_for(cancel_at_step=2).post(
        "/v1/images/generations/stream", json={"prompt": "p", "size": "256x256"}
    )
    frames = _frames(r)
    assert frames[-1] == "[DONE]", frames
    assert json.loads(frames[-2]) == {"type": "cancelled"}
    assert not any('"is_final": true' in f for f in frames)


def test_finished_stream_ends_with_the_final_image_then_done(client_for):
    frames = _frames(
        client_for(cancel_at_step=None).post(
            "/v1/images/generations/stream", json={"prompt": "p", "size": "256x256"}
        )
    )
    assert frames[-1] == "[DONE]" and json.loads(frames[-2])["is_final"] is True
