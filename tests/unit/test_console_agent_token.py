"""The agent routes use the engine credential the console was built with and no other: the admin token of this Mac must not
reach an engine on another host (review H45)."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from yunshu_console.agent import routes
from yunshu_engine import settings


@pytest.mark.parametrize("token", [None, "console-key"])
def test_the_admin_token_is_not_a_fallback(monkeypatch, tmp_path, token):
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "admin-secret")
    assert settings.get("YUNSHU_AUTH_TOKEN") == "admin-secret"
    seen: list[str | None] = []

    def engine(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": []})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        routes.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(engine), **kw),
    )
    monkeypatch.setattr(routes, "check_agent_access", lambda request: None)
    app = FastAPI()
    app.include_router(routes.build_router("http://other-host.example:8000", token))
    reply = TestClient(app).post(
        f"{routes.PREFIX}/sessions",
        json={"harness": "claude", "project": str(tmp_path)},
    )
    assert reply.status_code >= 400
    assert seen in ([], [None] if token is None else ["Bearer console-key"])
    assert seen, "the route never asked the engine: the test proves nothing"
