"""Every stream that fails after the 200 header ends in its protocol's own error object: a failure
while the request is being opened (before the first engine event) and an out-of-memory failure of
one choice of an n>1 chat stream, not a cut socket and not a generic 500 frame (SPEC-71)."""

from __future__ import annotations

import json

import pytest

from .harness import (
    FakeEngine,
    Script,
    asgi_call,
    assert_one_terminal,
    parse_sse,
    request_for,
    running_app,
)

SECRET = "secret detail /Users/someone/model.safetensors"

# dialect -> (module, function that opens the stream and runs inside the response generator)
OPENERS = {
    "openai": ("yunshu_gateway.routers.chat", "_open_chat_stream"),
    "anthropic": ("yunshu_gateway.routers.anthropic", "_open_stream"),
    "responses": ("yunshu_gateway.routers.responses", "_open_response_stream"),
}


@pytest.mark.parametrize("dialect", list(OPENERS))
async def test_failure_while_opening_the_stream_is_an_error_terminal(
    make_app, monkeypatch, dialect
):
    import importlib

    mod, name = OPENERS[dialect]
    module = importlib.import_module(mod)

    def boom(*a, **k):
        raise RuntimeError(SECRET)

    app = make_app(FakeEngine(Script.ok("a", "b")))
    path, body = request_for(dialect, True)
    async with running_app(
        app
    ):  # the warm-up request opened streams too: patch after it
        monkeypatch.setattr(module, name, boom)
        r = await asgi_call(app, "POST", path, body)
    assert r.status == 200
    assert_one_terminal(dialect, r.text)
    assert SECRET not in r.text
    if dialect == "openai":
        assert parse_sse(r.text)[-1][1] == "[DONE]"
        err = json.loads(parse_sse(r.text)[-2][1])["error"]
        assert err["type"] == "server_error" and err["message"]


async def test_n2_chat_stream_memory_failure_is_a_memory_error_object(make_app):
    app = make_app(FakeEngine(Script.error_after(1, MemoryError())))
    path, body = request_for("openai", True, n=2)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
    frames = parse_sse(r.text)
    assert frames[-1][1] == "[DONE]"
    err = json.loads(frames[-2][1])["error"]
    assert err["type"] == "memory_error", err
    assert {"message", "type", "param", "code"} <= set(err) or "code" in err


async def test_completions_stream_unknown_adapter_is_an_error_object(
    make_app, monkeypatch
):
    from fastapi import HTTPException

    from yunshu_gateway.routers import completions

    def missing(engine, adapter_id):
        if adapter_id:
            raise HTTPException(status_code=404, detail="adapter 'nope' not found")

    app = make_app(FakeEngine(Script.ok("a")))
    body = {"model": "m", "prompt": "hi", "stream": True, "lora_adapter": "nope"}
    monkeypatch.setattr(completions, "apply_lora_adapter", missing)
    async with running_app(app):
        r = await asgi_call(app, "POST", "/v1/completions", body)
    frames = parse_sse(r.text)
    assert frames[-1][1] == "[DONE]", r.text
    err = json.loads(frames[-2][1])["error"]
    assert "message" in err and "type" in err


async def test_n2_chat_stream_open_failure_ends_instead_of_hanging(
    make_app, monkeypatch
):
    from yunshu_gateway.routers import chat

    app = make_app(FakeEngine(Script.ok("a", "b")))
    path, body = request_for("openai", True, n=2)
    async with running_app(app):

        def boom(*a, **k):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(chat, "_open_chat_stream", boom)
        r = await asgi_call(app, "POST", path, body)
    frames = parse_sse(r.text)
    assert frames[-1][1] == "[DONE]"
    assert json.loads(frames[-2][1])["error"]["type"] == "server_error"
    assert SECRET not in r.text
