"""Multi-model mode (production: no pinned engine): documents, model aliases, wrong names."""

from __future__ import annotations

import json

import pytest

from tests.support.gateway_registry import registry
from yunshu_engine.model_manager import ModelManager, ModelType
from yunshu_gateway.main import create_app

from .faults.harness import FakeEngine, asgi_call, request_for, running_app

NAME = "served-model"


def _manager(monkeypatch, engine=None, load_error=None):
    manager = ModelManager(max_memory_bytes=0)
    manager.register_model(NAME, "/nonexistent", model_type=ModelType.LLM)
    entry = manager.get_entry(NAME)
    if load_error is None:
        entry.engine, entry.is_loaded = engine or FakeEngine(model=NAME), True
    else:

        async def fail(model_id, *a, **k):
            if manager.resolve_model_id(model_id) is None:
                raise KeyError(model_id)
            raise RuntimeError(load_error)

        monkeypatch.setattr(manager, "get_engine", fail)
    monkeypatch.setattr(registry(), "engine", None)
    monkeypatch.setattr(registry(), "model_manager", manager)
    return create_app()


DIALECTS = ["openai", "anthropic", "responses", "completions"]


def _request(dialect, stream, model):
    if dialect == "completions":
        return "/v1/completions", {"model": model, "prompt": "hi", "stream": stream}
    path, body = request_for(dialect, stream)
    return path, {**body, "model": model}


async def _post(app, path, body):
    async with running_app(app):
        return await asgi_call(app, "POST", path, body)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("asked", ["claude-sonnet-4-5", "org/Served-Model"])
async def test_an_aliased_name_reaches_the_served_model(
    monkeypatch, dialect, stream, asked
):
    monkeypatch.setenv("YUNSHU_MODEL_ALIASES", json.dumps({"claude-*": NAME}))
    path, body = _request(dialect, stream, asked)
    r = await _post(_manager(monkeypatch), path, body)
    assert r.status == 200, r.text
    assert "Hello" in r.text, r.text


@pytest.mark.parametrize("dialect", DIALECTS)
async def test_an_unknown_name_is_404(monkeypatch, dialect):
    path, body = _request(dialect, False, "no-such-model")
    r = await _post(_manager(monkeypatch), path, body)
    assert r.status == 404, r.text


@pytest.mark.parametrize("dialect", DIALECTS)
async def test_a_failed_load_is_503_with_the_reason(monkeypatch, dialect):
    path, body = _request(dialect, False, NAME)
    app = _manager(monkeypatch, load_error="not enough memory to load")
    r = await _post(app, path, body)
    assert r.status == 503, r.text
    assert "failed to load" in r.text and "not enough memory to load" not in r.text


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


async def test_an_alias_takes_the_served_models_sampling_defaults(
    monkeypatch, tmp_path
):
    from yunshu_gateway.sampling_defaults import model_path_for

    monkeypatch.setenv("YUNSHU_MODEL_ALIASES", json.dumps({"claude-*": NAME}))
    _manager(monkeypatch)
    entry = registry().model_manager.get_entry(NAME)
    entry.model_path = str(tmp_path)
    for asked in (NAME, "claude-x", "org/Served-Model"):
        assert model_path_for(registry(), asked) == str(tmp_path)


async def test_a_paused_server_keeps_its_retry_after(monkeypatch):
    from yunshu_engine.exceptions import ServingPausedError

    app = _manager(monkeypatch)

    async def paused(*a, **k):
        raise ServingPausedError("serving is paused")

    monkeypatch.setattr(registry().model_manager, "get_engine", paused)
    path, body = _request("anthropic", False, NAME)
    r = await _post(app, path, body)
    assert r.status == 503 and "retry-after" in r.headers, r.text


async def test_compaction_counts_with_the_requests_own_model(monkeypatch):
    from yunshu_gateway import responses_context as ctx

    class Tok:
        def encode(self, text, *a, **k):
            return [0] * 1000

    engine = FakeEngine(model=NAME)
    engine._tokenizer = Tok()
    _manager(monkeypatch, engine)
    words = [{"role": "user", "content": "short"}]
    assert ctx._count_tokens(registry(), words, NAME) >= 1000
    assert registry().engine_if_loaded("claude-x") is None  # no alias: nothing to read
