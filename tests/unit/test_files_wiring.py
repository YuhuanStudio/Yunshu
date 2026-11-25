"""Files API references inside generation requests (Anthropic documents, Responses input_file)."""

from __future__ import annotations

import base64

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.server_tools_helpers import FakeSearch, ScriptedInner, scripted_round
from yunshu_gateway import files_store
from yunshu_gateway.routers import anthropic, responses
from yunshu_gateway.server_tools import anthropic_loop, search
from yunshu_gateway.wire.parsers.responses_messages import (
    convert_to_messages,
    extract_input_text,
)


@pytest.fixture
def store(tmp_path, monkeypatch):

    # No engine or model manager left behind by an earlier test: documents resolve the engine.
    monkeypatch.setattr(registry(), "engine", None)
    monkeypatch.setattr(registry(), "model_manager", None)
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    files_store.reset_store()
    yield files_store.get_store()
    files_store.reset_store()
    search.set_provider_for_tests(None)


def test_anthropic_document_file_id_is_inlined_before_generation(store, monkeypatch):
    meta = store.put(
        b"The launch code is TANGERINE-7.", "notes.txt", mime_type="text/plain"
    )
    inner = ScriptedInner([([{"type": "text", "text": "ok"}], "end_turn")])

    monkeypatch.setattr(anthropic_loop, "engine_round", scripted_round(inner))
    search.set_provider_for_tests(FakeSearch())
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(anthropic.router, prefix="/v1")
    r = TestClient(app).post(
        "/v1/messages",
        json={
            "model": "m",
            "max_tokens": 50,
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {"type": "file", "file_id": meta["id"]},
                        },
                        {"type": "text", "text": "what is the code?"},
                    ],
                }
            ],
        },
    )
    assert r.status_code == 200, r.text
    doc = inner.requests[0].messages[0].content[0]
    assert doc["type"] == "text"
    assert "The launch code is TANGERINE-7." in doc["text"]
    assert "[Document 0" in doc["text"]


def test_anthropic_unknown_file_id_is_a_404(store):
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(anthropic.router, prefix="/v1")
    r = TestClient(app).post(
        "/v1/messages",
        json={
            "model": "m",
            "max_tokens": 50,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {"type": "file", "file_id": "file_" + "0" * 24},
                        }
                    ],
                }
            ],
        },
    )
    assert r.status_code == 404
    assert (
        r.json()["type"] == "error" and r.json()["error"]["type"] == "not_found_error"
    )


def test_input_file_text_is_inlined():
    data = "data:text/plain;base64," + base64.b64encode(b"alpha beta").decode()
    out = extract_input_text(
        [
            {"type": "input_text", "text": "summarize"},
            {"type": "input_file", "filename": "n.txt", "file_data": data},
        ]
    )
    assert "summarize" in out and "[file: n.txt]" in out and "alpha beta" in out
    pdf = "data:application/pdf;base64," + base64.b64encode(b"%PDF").decode()
    note = extract_input_text(
        [{"type": "input_file", "filename": "a.pdf", "file_data": pdf}]
    )
    assert "a.pdf" in note and "cannot be read" in note


def test_responses_input_file_id_is_resolved(store, monkeypatch):
    meta = store.put(b"hello from a file", "f.txt", mime_type="text/plain")
    seen = {}

    async def fake_inner(req, request):
        seen["messages"] = convert_to_messages(req)
        from fastapi.responses import JSONResponse

        return JSONResponse(
            {"id": "resp_x", "object": "response", "status": "completed", "output": []}
        )

    monkeypatch.setattr(responses, "_prewarm_response", fake_inner)
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(responses.router, prefix="/v1")
    r = TestClient(app).post(
        "/v1/responses",
        json={
            "model": "m",
            "generate": False,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_id": meta["id"]},
                        {"type": "input_text", "text": "read it"},
                    ],
                }
            ],
        },
    )
    assert r.status_code == 200, r.text
    content = seen["messages"][0]["content"]
    assert "hello from a file" in content and "read it" in content
