"""/v1/ocr had NO client-disconnect cancellation — the cancel
keystone (task.cancel can't stop a running generate on the max_workers=1 executor; the
engine must see its cancel_event) was propagated to VLM chat and audio/images, but
OCR + video were the missed single-shot-media siblings (grep: ocr.py had 0 cancel refs vs
audio 9 / images 6). Now OCR registers with the request tracker, runs both engine calls
under run_with_disconnect_guard, passes cancel_event to the VLM fallback (which honors it
between decode steps → real mid-gen stop), and unregisters in finally. The native path uses
a blocking mlx_vlm.generate (bounded, not interruptible) but the guard still frees the
handler + tracker slot promptly on disconnect.
"""

from __future__ import annotations

import asyncio
import os
import threading
import types

import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry


class _FakeOCR:
    def __init__(self):
        self.cancel_events = []

    async def extract_text(self, path, language=None, task="text", cancel_event=None):
        self.cancel_events.append(cancel_event)
        return {
            "text": "hello",
            "confidence": None,
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }


class _Gen:
    def __init__(self):
        self.cancel_event = threading.Event()


class _Tracker:
    def __init__(self):
        self.registered = []
        self.unregistered = []

    def register(self, rid, model):
        self.registered.append((rid, model))
        return _Gen()

    def unregister(self, rid):
        self.unregistered.append(rid)


@pytest.fixture
def _client(monkeypatch):
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    from yunshu_engine import request_tracker as rt_mod
    from yunshu_engine.ocr_engine import OCREngine

    a = OCREngine.__new__(OCREngine)
    fake = _FakeOCR()
    a.extract_text = fake.extract_text
    mgr = types.SimpleNamespace(
        list_entries=lambda: [
            types.SimpleNamespace(model_id="ocr-A", engine=a, is_loaded=True)
        ],
    )
    monkeypatch.setattr(registry(), "model_manager", mgr)

    tracker = _Tracker()
    monkeypatch.setattr(rt_mod, "get_request_tracker", lambda: tracker)

    from yunshu_gateway.main import create_app

    client = TestClient(create_app(), raise_server_exceptions=False)
    client._yunshu_tracker = tracker
    client._yunshu_fake_ocr = fake
    yield client
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def test_ocr_registers_and_unregisters_with_tracker(_client):
    resp = _client.post(
        "/v1/ocr",
        data={"model": "ocr-A", "task": "text"},
        files={
            "file": (
                "x.png",
                __import__("base64").b64decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
                ),
                "image/png",
            )
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["text"] == "hello"
    tracker = _client._yunshu_tracker
    # registered exactly once for this request, and unregistered in finally (no leak)
    assert len(tracker.registered) == 1
    assert tracker.registered[0][1] == "ocr-A"
    assert tracker.unregistered == [tracker.registered[0][0]]


def test_native_ocr_path_receives_the_disconnect_cancel_event(_client):
    """The native OCREngine path must get the request's cancel_event: the disconnect guard
    sets it, and Engine.generate stops the decode between steps (census B1 cancel gap)."""
    resp = _client.post(
        "/v1/ocr",
        data={"model": "ocr-A", "task": "text"},
        files={
            "file": (
                "x.png",
                __import__("base64").b64decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
                ),
                "image/png",
            )
        },
    )
    assert resp.status_code == 200, resp.text
    events = _client._yunshu_fake_ocr.cancel_events
    assert len(events) == 1
    assert events[0] is not None, "native OCR path got no cancel_event"


def test_a_dropped_ocr_request_sets_the_engine_cancel_event_and_frees_the_tracker(
    _client,
):
    """The disconnect guard runs the engine call: a client that drops mid-extraction sets the event the
    engine polls, and the tracker slot is released (no false 'busy')."""
    from tests.support.asgi_client import post_then_drop

    seen = {}

    async def slow_extract(path, language=None, task="text", cancel_event=None):
        try:
            for _ in range(250):  # 10 s if nothing cancels
                await asyncio.sleep(0.04)
        except asyncio.CancelledError:
            seen["cancelled"] = (
                cancel_event.is_set()
            )  # the guard sets the event, then cancels the await
            raise
        return {"text": "late"}

    list(registry().model_manager.list_entries())[0].engine.extract_text = slow_extract
    boundary = "b0undary"
    parts = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\nocr-A\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="x.png"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode()
        + __import__("base64").b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        + f"\r\n--{boundary}--\r\n".encode()
    )
    elapsed = asyncio.run(
        post_then_drop(
            _client.app,
            "/v1/ocr",
            None,
            raw=parts,
            content_type=f"multipart/form-data; boundary={boundary}".encode(),
        )
    )
    assert elapsed < 5, "OCR kept running after the client dropped"
    assert seen.get("cancelled"), "the engine never saw its cancel event"
    tracker = _client._yunshu_tracker
    assert tracker.unregistered == [tracker.registered[0][0]]
