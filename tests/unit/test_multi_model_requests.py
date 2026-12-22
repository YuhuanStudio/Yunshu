"""Multi-model mode (production: no pinned engine): documents, model aliases, wrong names."""

from __future__ import annotations

import pytest

from tests.support.gateway_registry import registry
from yunshu_engine.model_manager import ModelManager, ModelType
from yunshu_gateway.main import create_app

from .faults.harness import FakeEngine, asgi_call, running_app

NAME = "served-model"


def _manager(monkeypatch):
    manager = ModelManager(max_memory_bytes=0)
    manager.register_model(NAME, "/nonexistent", model_type=ModelType.LLM)
    entry = manager.get_entry(NAME)
    entry.engine, entry.is_loaded = FakeEngine(model=NAME), True
    monkeypatch.setattr(registry(), "engine", None)
    monkeypatch.setattr(registry(), "model_manager", manager)
    return create_app()


async def _post(app, path, body):
    async with running_app(app):
        return await asgi_call(app, "POST", path, body)


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
async def test_a_document_is_read_in_multi_model_mode(monkeypatch, path):
    source = {"type": "text", "media_type": "text/plain", "data": "the colour is blue"}
    body = {
        "model": NAME,
        "max_tokens": 16,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "document", "source": source},
                    {"type": "text", "text": "which colour?"},
                ],
            }
        ],
    }
    if path.endswith("count_tokens"):
        del body["max_tokens"]
    r = await _post(_manager(monkeypatch), path, body)
    assert r.status == 200, r.text
