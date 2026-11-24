"""Shared helpers of test_anthropic_version_2026.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def server():
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    from tests.support.engine_stub import loaded_engine, result
    from tests.support.gateway_registry import set_engine
    from yunshu_gateway.main import create_app

    engine = loaded_engine("Qwen3.8-27B")
    captured: dict = {}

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

    engine.generate = _fake
    set_engine(engine)
    client = TestClient(create_app(), raise_server_exceptions=False)
    yield client, captured
    set_engine(None)
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)
