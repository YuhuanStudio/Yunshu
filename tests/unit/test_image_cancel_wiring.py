"""The non-streaming image routes stop the diffusion when the client drops.

Only the streaming path once had the disconnect keystone: an abandoned n>1 request ran all n diffusions to
completion on the serial GPU executor. Driven through the real routes with an ImageGenEngine whose generate
methods wait on the cancel event they are handed: after the drop the engine must have seen its event set and
the n loop must not start the next image."""

from __future__ import annotations

import asyncio
import base64
import threading
import time

import pytest

from tests.support.asgi_client import post_then_drop
from tests.support.gateway_registry import registry
from yunshu_engine.image_engine import ImageGenEngine
from yunshu_gateway.main import create_app
from yunshu_gateway.routers import images as I  # noqa: E741,N812

PNG = base64.b64encode(b"not-a-real-png").decode()


class _Tracker:
    def __init__(self):
        self.reg, self.unreg = [], []

    def register(self, rid, model):
        self.reg.append(rid)
        return type("G", (), {"cancel_event": threading.Event()})()

    def unregister(self, rid):
        self.unreg.append(rid)


def test_register_helper_returns_cancel_event(monkeypatch):
    tracker = _Tracker()
    import yunshu_engine.request_tracker as rt

    monkeypatch.setattr(rt, "get_request_tracker", lambda: tracker)
    ev, tr, rid = I._register_image_cancel("z-image")
    assert isinstance(ev, threading.Event)
    assert tr is tracker and tracker.reg == [rid]
    I._unregister_image_cancel(tr, rid)
    assert tracker.unreg == [rid]


def test_register_helper_tracker_unavailable_is_safe(monkeypatch):
    import yunshu_engine.request_tracker as rt

    monkeypatch.setattr(
        rt, "get_request_tracker", lambda: (_ for _ in ()).throw(RuntimeError())
    )
    ev, tr, rid = I._register_image_cancel("m")
    assert ev is None and tr is None and rid.startswith("img-")
    I._unregister_image_cancel(tr, rid)  # must not raise


def _serve(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    eng = ImageGenEngine("/models/test-image")
    eng._transformer = object()
    eng.calls = 0
    eng.saw_cancel = 0

    async def wait_for_cancel(*a, cancel_event=None, **kw):
        eng.calls += 1
        try:
            for _ in range(500):  # 10 s if nothing cancels
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError()
                await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            # the guard sets the event, then cancels the awaiting task: either way the event must be set
            if cancel_event is not None and cancel_event.is_set():
                eng.saw_cancel += 1
            raise
        return [b"png"] if "image" in kw else b"png"

    for name in ("generate", "generate_controlled_image", "inpaint"):
        monkeypatch.setattr(eng, name, wait_for_cancel)
    monkeypatch.setattr(registry(), "engine", eng)
    monkeypatch.setattr(registry(), "model_manager", None)
    return eng, create_app()


ROUTES = {
    "variations": ("/v1/images/variations", {"image": PNG, "n": 3, "size": "256x256"}),
    "edits": (
        "/v1/images/edits",
        {"image": PNG, "prompt": "p", "n": 3, "size": "256x256"},
    ),
    "generations_control": (
        "/v1/images/generations",
        {"prompt": "p", "control_image": PNG, "n": 3, "size": "256x256"},
    ),
}


@pytest.mark.parametrize("name", sorted(ROUTES))
def test_dropped_image_request_cancels_and_skips_the_rest_of_n(monkeypatch, name):
    eng, app = _serve(monkeypatch)
    path, body = ROUTES[name]
    t0 = time.monotonic()
    asyncio.run(post_then_drop(app, path, body, drop_after=0.3))
    assert time.monotonic() - t0 < 6, f"{name} kept diffusing after the client dropped"
    assert eng.saw_cancel == 1, f"{name}: the engine never saw its cancel event"
    assert eng.calls == 1, f"{name} started image {eng.calls} of n=3 after the drop"
