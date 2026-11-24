import logging
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry


def test_a_refused_clear_names_and_logs_the_lease_holders(monkeypatch, caplog):
    from yunshu_engine import mlx_executor
    from yunshu_gateway.routers import monitoring, yunshu
    from yunshu_gateway.routers.yunshu import cache as yunshu_cache

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    monkeypatch.setattr(yunshu_cache, "_CLEAR_SETTLE_S", 0.0)
    engine = SimpleNamespace(
        has_active_requests=lambda: True,
        active_lease_holders=lambda: ["stream req-7 12.5s"],
    )
    monkeypatch.setattr(monitoring, "_collect_engines", lambda *_: [("m", engine)])
    monkeypatch.setattr(registry(), "model_manager", None, raising=False)
    monkeypatch.setattr(registry(), "engine", None, raising=False)
    monkeypatch.setattr(
        mlx_executor,
        "get_mlx_executor",
        lambda: None,
    )
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(yunshu.router, prefix="/v1")
    with caplog.at_level(logging.WARNING), TestClient(app) as client:
        r = client.post("/v1/yunshu/cache/clear")
    assert r.status_code == 409 and "stream req-7" in r.json()["detail"]
    assert any("stream req-7" in m for m in caplog.messages)


def test_a_clear_stops_a_generation_parked_for_adoption_instead_of_refusing(
    monkeypatch,
):
    import asyncio
    import threading

    from yunshu_engine import mlx_executor, orphan_adoption
    from yunshu_gateway.routers import monitoring, yunshu
    from yunshu_gateway.routers.yunshu import cache as yunshu_cache

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    monkeypatch.setattr(yunshu_cache, "_CLEAR_SETTLE_S", 2.0)
    cancel = threading.Event()
    engine = SimpleNamespace(
        # the parked generation holds the lease until its cancel arrives (FN release run 20261122-212248: 55 s, 409)
        has_active_requests=lambda: not cancel.is_set(),
        active_lease_holders=lambda: ["stream req-7 55.1s"],
    )
    monkeypatch.setattr(monitoring, "_collect_engines", lambda *_: [("m", engine)])
    monkeypatch.setattr(registry(), "model_manager", None, raising=False)
    monkeypatch.setattr(registry(), "engine", None, raising=False)

    monkeypatch.setattr(mlx_executor, "get_mlx_executor", lambda: None)
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(yunshu.router, prefix="/v1")
    adoption = orphan_adoption.get_registry()

    async def park():
        gen = orphan_adoption.Generation("k", cancel)
        gen.buffer = []
        adoption.detach(gen, 120.0, 4)
        return gen

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(park())
        assert not cancel.is_set() and adoption.snapshot()
        with TestClient(app) as client:
            r = client.post("/v1/yunshu/cache/clear")
        assert cancel.is_set()
        assert r.status_code != 409, r.text
    finally:
        adoption.cancel_all()
        loop.close()
