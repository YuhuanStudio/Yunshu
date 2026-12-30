"""A client can identify the server and find its extensions without model-name guessing."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.responses import StreamingResponse

from yunshu_gateway import health
from yunshu_gateway.middleware.live_cors import LiveCORSMiddleware
from yunshu_gateway.routers import ollama
from yunshu_gateway.x_yunshu import (
    YunshuExtensionsMiddleware,
    apply_keep_alive,
    note_ignored,
)


def test_version_names_features_and_follows_configuration(monkeypatch):
    app = FastAPI()
    app.include_router(health.router)
    client = TestClient(app)
    for interval, search, code in (("0", "none", "0"), ("2", "auto", "1")):
        monkeypatch.setenv("YUNSHU_PROGRESS_INTERVAL_S", interval)
        monkeypatch.setenv("YUNSHU_WEB_SEARCH_PROVIDER", search)
        monkeypatch.setenv("YUNSHU_CODE_EXECUTION", code)
        body = client.get("/version").json()
        assert body["service"] == "yunshu" and body["version"]
        f = body["features"]
        assert f["schema_version"] == 1
        assert f["progress"]["sse_comments"] == (interval != "0")
        assert f["server_tools"] == {
            "web_search": search != "none",
            "code_execution": code == "1",
        }
        assert f["requests"] == {
            "path": "/v1/requests",
            "poll": True,
            "cancel": True,
            "update": True,
        }
        assert f["leases"]["path"] == "/v1/yunshu/leases"
        assert f["event_stream"] == {"path": "/v1/yunshu/events", "transport": "sse"}


@pytest.mark.parametrize("path", ["/version", "/api/version", "/missing"])
def test_compatibility_and_error_responses_identify_the_server(path, monkeypatch):
    monkeypatch.setenv("YUNSHU_CORS_ORIGINS", "*")
    app = FastAPI()
    app.include_router(health.router)
    app.include_router(ollama.router)
    app.add_middleware(YunshuExtensionsMiddleware)
    app.add_middleware(LiveCORSMiddleware)
    response = TestClient(app).get(path, headers={"Origin": "https://client.example"})
    assert response.headers["X-Yunshu-Server"] == "yunshu"
    assert "X-Yunshu-Server" in response.headers["access-control-expose-headers"]


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("admin", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_keep_alive_reporting_survives_adapters_and_preserves_other_fields(
    path, admin, streaming, monkeypatch
):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "0")
    app = FastAPI()
    changed = []
    registry = SimpleNamespace(
        model_manager=SimpleNamespace(set_keep_alive=lambda *args: changed.append(args))
    )

    @app.post(path)
    async def answer(request: Request):
        request.state.principal = SimpleNamespace(
            scopes={"admin" if admin else "infer"}
        )
        note_ignored(SimpleNamespace(prediction="unused"), ("prediction",))
        apply_keep_alive(registry, "m", -1, request)
        note_ignored(SimpleNamespace(verbosity="low"), ("verbosity",))
        if streaming:
            return StreamingResponse(
                iter(["data: [DONE]\n\n"]), media_type="text/event-stream"
            )
        return {
            "choices": [{"text": "hello"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    app.add_middleware(YunshuExtensionsMiddleware)
    response = TestClient(app).post(path, json={})
    assert response.status_code == 200
    ignored = response.headers["X-Yunshu-Ignored-Fields"].split(",")
    assert set(ignored) == (
        {"prediction", "verbosity"} | (set() if admin else {"keep_alive"})
    )
    assert changed == ([("m", float("inf"))] if admin else [])
    if path.startswith("/v1") and not streaming:
        assert set(response.json()["x_yunshu"]["ignored_fields"]) == set(ignored)
