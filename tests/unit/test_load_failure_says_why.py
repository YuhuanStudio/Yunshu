"""A model that cannot load for want of a package says which one and how to install it, on every route that loads."""

import pytest
from fastapi.testclient import TestClient

from yunshu_engine.exceptions import ModelLoadError

_WHY = (
    "Z-Image needs the mflux package. Install the extra: pip install yunshu[imagegen]"
)


@pytest.fixture
def client(monkeypatch):
    from yunshu_engine.model_manager import ModelManager
    from yunshu_gateway.main import create_app

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    manager = ModelManager()

    async def refuse(name, *a, **kw):
        raise ModelLoadError(_WHY, model_name=name)

    monkeypatch.setattr(manager, "get_engine", refuse)
    monkeypatch.setattr(manager, "resolve_model_id", lambda name: name)
    app = create_app()
    monkeypatch.setattr(app.state.registry, "model_manager", manager)
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    "path,body",
    [
        ("/v1/models/load", {"model": "z"}),
        ("/v1/images/generations", {"model": "z", "prompt": "x"}),
        ("/v1/chat/completions", {"model": "z", "messages": [{"role": "user", "content": "x"}]}),
    ],
)  # fmt: skip
def test_the_reason_reaches_the_caller(client, path, body):
    r = client.post(path, json=body)
    assert r.status_code == 503, r.text
    error = r.json()["error"]
    assert _WHY in error["message"]
    assert "do what the message says" in str(error)
