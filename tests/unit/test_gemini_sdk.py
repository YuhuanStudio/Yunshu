"""The official google-genai SDK against the Gemini routes (scripted chat route, real socket).

Skipped when the SDK is not installed (it is a dev dependency); the same calls run against a real
server in scripts/research/route_checks.py (gemini_generate).
"""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pytest

genai = pytest.importorskip("google.genai")

import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from tests.support.stream_scenarios import scripted_chat_round
from yunshu_gateway.routers import gemini  # noqa: E402

CHAT = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "stream_golden.json").read_text()
)
_NAMES = {k.split("/", 1)[1] for k in CHAT if k.startswith("chat/")}


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    from yunshu_gateway.routers import chat

    monkeypatch.setattr(chat, "_record_metrics", lambda *a, **k: None)


@pytest.fixture(name="server")
def _server(monkeypatch):
    def pick(req):
        return req.model if req.model in _NAMES else "text"

    monkeypatch.setattr(gemini, "chat_round", scripted_chat_round(pick))
    app = FastAPI()
    app.include_router(gemini.router)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    t.join(5)


def _client(base: str):
    return genai.Client(
        api_key="k", http_options={"base_url": base, "api_version": "v1beta"}
    )


def test_generate_content_and_stream_agree(server):
    c = _client(server)
    out = c.models.generate_content(model="text", contents="hi")
    streamed = "".join(
        ch.text or ""
        for ch in c.models.generate_content_stream(model="text", contents="hi")
    )
    assert out.text and out.text == streamed
    assert out.usage_metadata.prompt_token_count > 0
    assert out.candidates[0].finish_reason.name == "STOP"


def test_function_call_part(server):
    c = _client(server)
    out = c.models.generate_content(model="tool_call_only", contents="hi")
    calls = out.function_calls
    assert calls and calls[0].name and isinstance(calls[0].args, dict)


def test_server_refusals_are_typed_client_errors(server):
    c = _client(server)
    with pytest.raises(genai.errors.ClientError) as e:
        c.models.generate_content(
            model="text", contents="hi", config={"candidate_count": 2}
        )
    assert e.value.code == 400 and e.value.status == "INVALID_ARGUMENT"
