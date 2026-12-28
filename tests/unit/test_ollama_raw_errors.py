"""``/api/generate`` with ``raw``: a completion that failed is an error, not an empty answer."""

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from yunshu_gateway.routers import completions, ollama


@pytest.mark.parametrize("error", [{"message": "no memory"}, "no memory"])
def test_a_failed_completion_keeps_its_status(monkeypatch, error):
    async def failed(*a, **k):
        return JSONResponse(status_code=507, content={"error": error})

    monkeypatch.setattr(completions, "create_completion", failed)
    monkeypatch.setattr(ollama, "_native_model_id", lambda registry, model: model)
    monkeypatch.setattr("yunshu_gateway.auth_guard.check_permission", lambda *a: None)
    app = FastAPI()
    app.state.registry = None
    app.include_router(ollama.router)
    r = TestClient(app).post(
        "/api/generate",
        json={"model": "m", "prompt": "x", "raw": True, "stream": False},
    )
    assert r.status_code == 507 and "no memory" in r.text
