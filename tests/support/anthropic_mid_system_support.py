"""Shared helpers of test_anthropic_mid_system.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def _engine():
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    from tests.support.engine_stub import loaded_engine
    from tests.support.gateway_registry import set_engine

    engine = loaded_engine("test-model")
    yield engine, set_engine
    set_engine(None)
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def _captured_messages(engine, set_engine, monkeypatch, model_name, body):
    from tests.support.engine_stub import result
    from yunshu_gateway.main import create_app

    engine._model_path = model_name
    set_engine(engine)
    captured = {}

    async def _fake(*args, **kwargs):
        captured["messages"] = kwargs.get("messages", kwargs.get("prompt"))
        return result(
            text="ok",
            new_text="ok",
            prompt_tokens=1,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    monkeypatch.setattr(engine, "generate", _fake)
    client = TestClient(create_app(), raise_server_exceptions=False)
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200, r.text
    return captured["messages"]
