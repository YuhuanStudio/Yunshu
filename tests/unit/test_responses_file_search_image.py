"""Responses file_search over uploaded files and the image_generation tool, run inside the server-tool loop
(scripted generation rounds; real Files store in a temp dir; fake image engine)."""

from __future__ import annotations

import base64

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.server_tools_responses_helpers import (
    ScriptedResponses,
    call,
    scripted_responses_round,
    text,
)
from yunshu_gateway import files_store
from yunshu_gateway.routers import images, responses
from yunshu_gateway.server_tools import responses_loop
from yunshu_gateway.server_tools.filesearch import is_file_id


@pytest.fixture
def make(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    monkeypatch.setattr(files_store, "_store", None)

    def _make(rounds):
        inner = ScriptedResponses(rounds)
        monkeypatch.setattr(
            responses_loop, "engine_round", scripted_responses_round(inner)
        )
        app = FastAPI()
        app.state.registry = registry()
        app.include_router(responses.router, prefix="/v1")
        return TestClient(app), inner

    yield _make
    monkeypatch.setattr(files_store, "_store", None)


def put(name: str, data: bytes) -> str:
    return files_store.get_store().put(data, name, "assistants")["id"]


def body(tools, **kw):
    return {
        "model": "m",
        "input": "what is the code word?",
        "tools": tools,
        "store": False,
        **kw,
    }


def test_file_search_finds_passages_and_cites_the_file(make):
    fid = put(
        "notes.txt",
        b"The launch code word is BLUEBERRY.\n\nUnrelated paragraph about gardening.",
    )
    put("other.txt", b"Nothing about it here, only tomatoes.")
    c, inner = make(
        [
            [call("file_search", {"query": "launch code word"})],
            [text("The code word is BLUEBERRY [1].")],
        ]
    )
    r = c.post(
        "/v1/responses",
        json=body(
            [{"type": "file_search", "vector_store_ids": [fid]}],
            include=["file_search_call.results"],
        ),
    )
    assert r.status_code == 200, r.text
    m = r.json()
    fs, msg = m["output"]
    assert fs["type"] == "file_search_call" and fs["status"] == "completed"
    assert fs["queries"] == ["launch code word"]
    assert (
        fs["results"][0]["file_id"] == fid and "BLUEBERRY" in fs["results"][0]["text"]
    )
    ann = msg["content"][0]["annotations"][0]
    assert (
        ann["type"] == "file_citation"
        and ann["file_id"] == fid
        and ann["filename"] == "notes.txt"
    )
    # the model saw the passage as a tool result
    assert "BLUEBERRY" in inner.requests[1].input[-1].output
    # only the named file was searched
    assert "tomatoes" not in inner.requests[1].input[-1].output


def test_file_search_without_ids_searches_every_file_and_vector_stores_are_a_400(make):
    put("a.txt", b"alpha beta gamma delta")
    c, _ = make([[call("file_search", {"query": "gamma"})], [text("ok [1]")]])
    r = c.post("/v1/responses", json=body([{"type": "file_search"}]))
    assert r.status_code == 200
    assert r.json()["output"][0]["status"] == "completed"
    c2, _ = make([[text("x")]])
    bad = c2.post(
        "/v1/responses",
        json=body([{"type": "file_search", "vector_store_ids": ["vs_123"]}]),
    )
    assert bad.status_code == 400 and "vector stores are not served" in bad.text


def test_is_file_id():
    assert is_file_id("file-" + "a" * 24) and not is_file_id("vs_123")


class FakeImageEngine:
    default_steps = 4

    async def generate_image(self, **kw):
        self.kw = kw
        return b"\x89PNG\r\n\x1a\nfake"


def test_image_generation_tool_returns_the_image_item(make, monkeypatch):
    eng = FakeImageEngine()
    monkeypatch.setattr(images, "_select_image_engine", lambda reg, mgr, model: eng)
    c, inner = make(
        [
            [call("image_generation", {"prompt": "a red kite", "size": "512x512"})],
            [text("Here is your kite.")],
        ]
    )
    r = c.post("/v1/responses", json=body([{"type": "image_generation"}]))
    assert r.status_code == 200, r.text
    ig = r.json()["output"][0]
    assert ig["type"] == "image_generation_call" and ig["status"] == "completed"
    assert base64.b64decode(ig["result"]).startswith(b"\x89PNG")
    assert ig["revised_prompt"] == "a red kite" and ig["size"] == "512x512"
    assert eng.kw["width"] == 512 and eng.kw["prompt"] == "a red kite"
    assert "shown to the user" in inner.requests[1].input[-1].output


def test_image_generation_without_a_loaded_model_is_a_failed_call(make, monkeypatch):
    monkeypatch.setattr(images, "_select_image_engine", lambda reg, mgr, model: None)
    c, _ = make([[call("image_generation", {"prompt": "x"})], [text("sorry")]])
    r = c.post("/v1/responses", json=body([{"type": "image_generation"}]))
    assert r.json()["output"][0]["status"] == "failed"


def test_streams_carry_the_call_events(make, monkeypatch):
    from tests.support.server_tools_responses_helpers import parse_sse

    fid = put("a.txt", b"alpha beta gamma")
    c, _ = make([[call("file_search", {"query": "gamma"})], [text("ok [1]")]])
    r = c.post(
        "/v1/responses",
        json=body([{"type": "file_search", "vector_store_ids": [fid]}], stream=True),
    )
    names = [n for n, _ in parse_sse(r.text)]
    assert "response.file_search_call.searching" in names
    assert "response.file_search_call.completed" in names
    assert names[-1] == "response.completed"
    eng = FakeImageEngine()
    monkeypatch.setattr(images, "_select_image_engine", lambda reg, mgr, model: eng)
    c2, _ = make([[call("image_generation", {"prompt": "kite"})], [text("done")]])
    r2 = c2.post(
        "/v1/responses", json=body([{"type": "image_generation"}], stream=True)
    )
    names2 = [n for n, _ in parse_sse(r2.text)]
    assert "response.image_generation_call.generating" in names2
    assert "response.image_generation_call.completed" in names2
