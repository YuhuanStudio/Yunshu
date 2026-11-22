import logging
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient


def test_a_refused_clear_names_and_logs_the_lease_holders(monkeypatch, caplog):
    from yunshu_engine import mlx_executor
    from yunshu_gateway.routers import monitoring, yunshu

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    monkeypatch.setattr(yunshu, "_CLEAR_SETTLE_S", 0.0)
    engine = SimpleNamespace(
        has_active_requests=lambda: True,
        active_lease_holders=lambda: ["stream req-7 12.5s"],
    )
    monkeypatch.setattr(monitoring, "_collect_engines", lambda *_: [("m", engine)])
    monkeypatch.setattr(yunshu, "get_model_manager", lambda: None, raising=False)
    monkeypatch.setattr(yunshu, "get_engine", lambda: None, raising=False)
    monkeypatch.setattr(
        mlx_executor,
        "get_mlx_executor",
        lambda: None,
    )
    app = FastAPI()
    app.include_router(yunshu.router, prefix="/v1")
    with caplog.at_level(logging.WARNING), TestClient(app) as client:
        r = client.post("/v1/yunshu/cache/clear")
    assert r.status_code == 409 and "stream req-7" in r.json()["detail"]
    assert any("stream req-7" in m for m in caplog.messages)
