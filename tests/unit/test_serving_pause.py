"""Maintenance pause (ModelManager.pause_serving): the gateway stays up, every model is unloaded, inference
gets 503 + Retry-After, and resume hands back the models to reload. A measurement window used to stop the
whole service, which took /v1/models, /health and the console down with it."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from yunshu_engine.exceptions import ServingPausedError
from yunshu_engine.model_manager import ModelEntry, ModelManager, ModelType
from yunshu_gateway.guards import GatewayGuardsMiddleware


class _Engine:
    def __init__(self, busy: bool = False):
        self.busy = busy
        self.stopped = False

    def has_active_requests(self):
        return self.busy

    async def stop(self):
        self.stopped = True


def _mgr(busy: bool = False):
    mgr = ModelManager()
    eng = _Engine(busy)
    mgr._entries["m"] = ModelEntry(
        model_id="m",
        model_path="/x",
        model_type=ModelType.LLM,
        engine=eng,
        is_loaded=True,
        estimated_bytes=0,
    )
    return mgr, eng


@pytest.mark.asyncio
async def test_pause_unloads_and_refuses_loads_then_resume_returns_reload_list():
    mgr, eng = _mgr()
    out = await mgr.pause_serving("speed window", drain_timeout_s=1)
    assert out["unloaded"] == ["m"] and out["forced"] is False
    assert eng.stopped and not mgr._entries["m"].is_loaded
    assert mgr.paused["reason"] == "speed window"
    with pytest.raises(ServingPausedError):
        await mgr.get_engine("m")
    assert mgr.resume_serving() == ["m"]
    assert mgr.paused is None


@pytest.mark.asyncio
async def test_pause_waits_for_in_flight_request_before_unloading():
    mgr, eng = _mgr(busy=True)

    async def finish():
        await asyncio.sleep(0.4)
        assert not eng.stopped  # still serving its request
        eng.busy = False

    _, out = await asyncio.gather(finish(), mgr.pause_serving("w", drain_timeout_s=5))
    assert out["forced"] is False and eng.stopped


@pytest.mark.asyncio
async def test_pause_forces_after_drain_timeout():
    mgr, eng = _mgr(busy=True)
    out = await mgr.pause_serving("w", drain_timeout_s=0.3)
    assert out["forced"] is True and eng.stopped


def _app(paused: dict | None):
    app = FastAPI()
    manager = SimpleNamespace(paused=paused)
    app.state.registry = SimpleNamespace(model_manager=manager)

    @app.get("/v1/models")
    async def models():
        return {"data": []}

    @app.post("/v1/chat/completions")
    async def chat():
        return {"ok": True}

    @app.post("/v1/messages")
    async def messages():
        return {"ok": True}

    app.add_middleware(GatewayGuardsMiddleware, max_request_size=1 << 20)
    return TestClient(app)


def test_guard_refuses_inference_but_keeps_models_route():
    c = _app({"reason": "speed window", "retry_after_s": 30})
    assert c.get("/v1/models").status_code == 200
    r = c.post("/v1/chat/completions", json={})
    assert r.status_code == 503 and r.headers["retry-after"] == "30"
    assert r.json()["error"]["code"] == "serving_paused"
    r = c.post("/v1/messages", json={})
    assert r.status_code == 503 and r.json()["error"]["type"] == "overloaded_error"


def test_guard_passes_inference_when_not_paused():
    c = _app(None)
    assert c.post("/v1/chat/completions", json={}).status_code == 200


@pytest.mark.asyncio
async def test_a_pause_ends_by_itself_and_survives_a_restart(tmp_path, monkeypatch):
    from yunshu_engine import model_manager as mm

    now = [1_000_000.0]
    monkeypatch.setattr(mm.time, "time", lambda: now[0])
    state = tmp_path / "pause.json"
    mgr, _ = _mgr()
    mgr.keep_pause_in(state)
    await mgr.pause_serving("gpu window", drain_timeout_s=1, max_s=60)

    # a restarted server comes back paused, with the reload list
    again, eng = _mgr()
    again.keep_pause_in(state)
    assert again.paused["reason"] == "gpu window"
    with pytest.raises(ServingPausedError):
        await again.get_engine("m")

    # posting the pause again renews it
    now[0] += 50
    await again.pause_serving("gpu window", drain_timeout_s=1, max_s=60)
    now[0] += 50
    assert again.expire_pause() == [] and again.paused is not None
    now[0] += 11
    assert again.paused is None  # nobody is refused after the end
    assert again.expire_pause() == ["m"]
    assert not state.exists() and again.expire_pause() == []

    stale = _mgr()[0]
    state.write_text('{"reason": "x", "until": 1, "retry_after_s": 5, "reload": []}')
    stale.keep_pause_in(state)
    assert stale.paused is None and not state.exists()


@pytest.mark.asyncio
async def test_resume_removes_the_saved_pause(tmp_path):
    state = tmp_path / "pause.json"
    mgr, _ = _mgr()
    mgr.keep_pause_in(state)
    await mgr.pause_serving("w", drain_timeout_s=1)
    assert state.exists()
    mgr.resume_serving()
    assert not state.exists()


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/chat/completions"])
def test_wire_retry_after_never_exceeds_60(path):
    """Clients stop retrying and show the error when asked to wait longer than a minute."""
    from yunshu_gateway.guards import paused_response

    r = paused_response(path, "benchmark", 600)
    assert r.status_code == 503 and r.headers["retry-after"] == "60"
    assert b"benchmark" in r.body
    assert paused_response(path, "benchmark", 20).headers["retry-after"] == "20"


@pytest.mark.asyncio
async def test_an_expired_pause_cannot_be_renewed(monkeypatch):
    from yunshu_engine import model_manager as mm

    now = [1_000_000.0]
    monkeypatch.setattr(mm.time, "time", lambda: now[0])
    mgr, _ = _mgr()
    await mgr.pause_serving("w", drain_timeout_s=1, max_s=60)
    now[0] += 61  # expired, the sweep has not run: a model got loaded again
    entry = mgr._entries["m"]
    entry.engine, entry.is_loaded = _Engine(), True
    out = await mgr.pause_serving("w", drain_timeout_s=1, max_s=60)
    assert out["unloaded"] == ["m"] and mgr.paused["reload"] == ["m"]


@pytest.mark.asyncio
async def test_one_failed_reload_does_not_drop_the_others(monkeypatch):
    mgr, _ = _mgr()
    loaded = []

    async def load(model_id, *a):
        loaded.append(model_id)
        if model_id == "bad":
            raise RuntimeError("boom")

    monkeypatch.setattr(mgr, "_get_engine", load)
    monkeypatch.setattr(mgr, "expire_pause", lambda: ["bad", "good"])
    task = asyncio.create_task(mgr.sweep_loop(100))
    for _ in range(50):
        await asyncio.sleep(0.01)
        if len(loaded) == 2:
            break
    task.cancel()
    assert loaded == ["bad", "good"]


@pytest.mark.asyncio
async def test_pause_snapshot_survives_concurrent_resume(monkeypatch):
    mgr, _ = _mgr()

    def paused_then_resumed(self):
        self._paused = None
        return {"reason": "maintenance", "retry_after_s": 17}

    monkeypatch.setattr(ModelManager, "paused", property(paused_then_resumed))
    with pytest.raises(ServingPausedError, match="maintenance"):
        await mgr._get_engine("m")


def _held_app(paused):
    c = _app(paused)
    manager = c.app.state.registry.model_manager
    manager.waiting_requests = 0
    return c, manager


def test_a_held_request_is_counted_and_answered_when_the_pause_ends():
    c, manager = _held_app({"reason": "w", "retry_after_s": 5, "wait_s": 30})
    seen = []

    def whoever_paused():
        for _ in range(400):
            if manager.waiting_requests:
                seen.append(manager.waiting_requests)
                manager.paused = None
                return
            time.sleep(0.01)

    t = threading.Thread(target=whoever_paused)
    t.start()
    r = c.post("/v1/chat/completions", json={"a": 1})
    t.join()
    assert r.status_code == 200 and seen == [1]
    assert manager.waiting_requests == 0


def test_a_held_request_is_refused_when_the_pause_does_not_end():
    c, manager = _held_app({"reason": "w", "retry_after_s": 5, "wait_s": 0.2})
    r = c.post("/v1/chat/completions", json={})
    assert r.status_code == 503 and r.json()["error"]["code"] == "serving_paused"
    assert manager.waiting_requests == 0
    assert c.get("/v1/models").status_code == 200


def test_a_background_request_waits_out_the_pause_and_is_not_counted():
    """It would end the pause it waits for, and past ``wait_s`` it would be refused although nobody waits for it."""
    c, manager = _held_app({"reason": "w", "retry_after_s": 5, "wait_s": 0.1})
    seen = []

    def end_it_later():
        for _ in range(40):  # four times wait_s
            seen.append(manager.waiting_requests)
            time.sleep(0.01)
        manager.paused = None

    t = threading.Thread(target=end_it_later)
    t.start()
    r = c.post(
        "/v1/chat/completions", json={"a": 1}, headers={"X-Yunshu-Class": "background"}
    )
    t.join()
    assert r.status_code == 200 and set(seen) == {0}
    assert manager.waiting_requests == 0


@pytest.mark.asyncio
async def test_the_state_of_a_pause_says_how_many_wait():
    mgr, _ = _mgr()
    await mgr.pause_serving("w", drain_timeout_s=1, wait_s=60)
    mgr.waiting_requests += 2
    assert mgr.paused["wait_s"] == 60 and mgr.paused["waiting"] == 2
    await mgr.pause_serving("w", max_s=10)  # a renewal keeps how requests are treated
    assert mgr.paused["wait_s"] == 60
