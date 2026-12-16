"""Responses `background: true` with `stream: true` and with server tools: the generation outlives
the HTTP request, its events are kept, and `GET /v1/responses/{id}?stream=true&starting_after=N`
resumes them."""

from __future__ import annotations

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.server_tools_helpers import FakeSearch
from tests.support.server_tools_responses_helpers import (
    ScriptedResponses,
    call,
    parse_sse,
    scripted_responses_round,
    text,
)
from yunshu_gateway import stored_responses
from yunshu_gateway.routers import responses
from yunshu_gateway.server_tools import responses_loop, search


@pytest.fixture
def make(monkeypatch):
    search.set_provider_for_tests(None)
    real = responses.create_response
    stored_responses.clear_stored_responses()

    def _make(rounds):
        inner = ScriptedResponses(rounds)

        async def scripted(req, request):
            rid = getattr(request.state, "_forced_response_id", None)
            res = await inner(req, request)
            if rid is None:
                return res
            request.state._forced_response_id = None
            body = res.body_iterator
            # This wrapper serves two callers: the dispatch-scripted branch (the response the
            # client polls — a background re-entry carries store=True) and engine_round (the
            # server-tools loop's internal rounds — _inner_request sets store=False, and the
            # loop stores its own terminal payload). Storing an internal round overwrote the
            # polled response with intermediate state: the first round's response.completed
            # carries the un-swallowed function_call item, and the test's _wait_status poller
            # read it ("['function_call'] != ['file_search_call', 'message']" — reproduced
            # locally ~5% per file run and three times in full-suite runs; a file_search
            # execution yields to a thread, which widened the window).
            store = bool(getattr(req, "store", False))

            async def storing():
                async for chunk in body:
                    chunk = chunk.replace(b"resp-inner", rid.encode())
                    yield chunk
                    if not store:
                        continue
                    for name, data in parse_sse(chunk.decode()):
                        if name == "response.completed":
                            queued = stored_responses.get_stored_response(rid) or {}
                            stored_responses.store_response(
                                rid,
                                {
                                    **data["response"],
                                    "id": rid,
                                    "_owner": queued.get("_owner"),
                                },
                            )

            res.body_iterator = storing()
            return res

        async def dispatch(req, request):
            # The request the client sent runs the real handler; the generation rounds it
            # issues (function tools only, through the loop's engine_round) are scripted.
            if any(
                t.type in ("web_search", "mcp", "file_search", "image_generation")
                for t in (req.tools or [])
            ):
                return await real(req, request)
            return await scripted(req, request)

        monkeypatch.setattr(responses, "create_response", dispatch)
        monkeypatch.setattr(
            responses_loop, "engine_round", scripted_responses_round(scripted)
        )
        app = FastAPI()
        app.state.registry = registry()
        app.include_router(responses.router, prefix="/v1")
        # One event loop for the whole test (entered client): without it every request runs on its own portal and a
        # background task is cancelled when the request that created it returns. A tool that yields (file_search's
        # to_thread) then failed the response at random ("background generation failed", 12-15).
        client = TestClient(app)
        client.__enter__()
        opened.append(client)
        return client, inner

    opened: list = []
    yield _make
    for client in opened:
        client.__exit__(None, None, None)
    search.set_provider_for_tests(None)


def _wait_status(c, rid, want, secs=5):
    end = time.time() + secs
    while time.time() < end:
        got = c.get(f"/v1/responses/{rid}").json()
        if got["status"] in want:
            return got
        time.sleep(0.02)
    raise AssertionError(f"{rid} never reached {want}: {got}")


def test_background_stream_streams_then_resumes(make):
    c, _ = make([[text("hello there")]])
    body = {"model": "m", "input": "hi", "background": True, "stream": True}
    r = c.post("/v1/responses", json=body)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    names = [n for n, _ in events]
    assert names[0] == "response.created" and names[-1] == "response.completed"
    rid = events[0][1]["response"]["id"]
    done = _wait_status(c, rid, ("completed",))
    assert done["output"][0]["content"][0]["text"] == "hello there"
    seqs = [d["sequence_number"] for _, d in events]
    cut = seqs[2]
    again = c.get(
        f"/v1/responses/{rid}", params={"stream": "true", "starting_after": cut}
    )
    assert again.status_code == 200
    rest = parse_sse(again.text)
    assert [d["sequence_number"] for _, d in rest] == [s for s in seqs if s > cut]
    full = parse_sse(c.get(f"/v1/responses/{rid}", params={"stream": "true"}).text)
    assert [d["sequence_number"] for _, d in full] == seqs


def test_stream_of_a_non_background_response_is_400(make):
    c, _ = make([[text("x")]])
    r = c.post("/v1/responses", json={"model": "m", "input": "hi", "background": True})
    rid = r.json()["id"]
    _wait_status(c, rid, ("completed",))
    got = c.get(f"/v1/responses/{rid}", params={"stream": "true"})
    assert got.status_code == 400
    assert got.json()["error"]["code"] == "response_not_streamable"


def test_background_with_web_search_runs_the_loop(make):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make([[call("web_search", {"query": "yunshu"})], [text("found it")]])
    body = {
        "model": "m",
        "input": "find yunshu",
        "tools": [{"type": "web_search"}],
        "background": True,
    }
    r = c.post("/v1/responses", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "queued"
    done = _wait_status(c, r.json()["id"], ("completed", "failed"))
    assert done["status"] == "completed"
    assert [i["type"] for i in done["output"]] == ["web_search_call", "message"]


def test_background_stream_with_web_search_keeps_its_id(make):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make([[call("web_search", {"query": "yunshu"})], [text("found it")]])
    body = {
        "model": "m",
        "input": "find yunshu",
        "tools": [{"type": "web_search"}],
        "background": True,
        "stream": True,
    }
    r = c.post("/v1/responses", json=body)
    assert r.status_code == 200, r.text
    events = parse_sse(r.text)
    rid = events[0][1]["response"]["id"]
    assert events[-1][0] == "response.completed"
    done = _wait_status(c, rid, ("completed", "failed"))
    assert done["status"] == "completed" and done["id"] == rid


def test_cancel_a_background_stream(make):
    c, _ = make([[text("x")]])
    r = c.post(
        "/v1/responses",
        json={"model": "m", "input": "hi", "background": True, "stream": True},
    )
    rid = parse_sse(r.text)[0][1]["response"]["id"]
    # finished already: cancel reports the terminal state, as the hosted API does
    got = c.post(f"/v1/responses/{rid}/cancel")
    assert got.status_code == 200
    assert got.json()["status"] in ("completed", "cancelled")


def _bg_tool_run(make, rounds, tools):
    c, _ = make(rounds)
    r = c.post(
        "/v1/responses",
        json={"model": "m", "input": "q", "tools": tools, "background": True},
    )
    assert r.status_code == 200, r.text
    done = _wait_status(c, r.json()["id"], ("completed", "failed"))
    assert done["status"] == "completed", done.get("error")
    return done


def test_background_with_image_generation_runs_the_loop(make, monkeypatch):
    from yunshu_gateway.routers import images

    class Eng:
        default_steps = 4

        async def generate_image(self, **kw):
            return b"\x89PNG\r\n\x1a\nx"

    monkeypatch.setattr(images, "_select_image_engine", lambda reg, mgr, model: Eng())
    done = _bg_tool_run(
        make,
        [[call("image_generation", {"prompt": "kite"})], [text("found it")]],
        [{"type": "image_generation"}],
    )
    assert [i["type"] for i in done["output"]] == ["image_generation_call", "message"]


def test_background_with_file_search_runs_the_loop(make, monkeypatch, tmp_path):
    from yunshu_gateway import files_store

    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    monkeypatch.setattr(files_store, "_store", None)
    fid = files_store.get_store().put(b"alpha beta gamma", "a.txt", "assistants")["id"]
    done = _bg_tool_run(
        make,
        [[call("file_search", {"query": "gamma"})], [text("found it")]],
        [{"type": "file_search", "vector_store_ids": [fid]}],
    )
    assert [i["type"] for i in done["output"]] == ["file_search_call", "message"]
    monkeypatch.setattr(files_store, "_store", None)


def test_background_file_search_tool_error_still_completes(make, monkeypatch, tmp_path):
    """A failing file_search (unknown file id) is a failed tool call inside a completed response, not a failed response."""
    from yunshu_gateway import files_store

    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    monkeypatch.setattr(files_store, "_store", None)
    store = files_store.get_store()
    missing = store.put(b"x", "x.txt", "assistants")["id"]
    store.delete(missing)  # a well-formed id whose file is gone
    done = _bg_tool_run(
        make,
        [[call("file_search", {"query": "gamma"})], [text("nothing found")]],
        [{"type": "file_search", "vector_store_ids": [missing]}],
    )
    assert [i["type"] for i in done["output"]] == ["file_search_call", "message"]
    monkeypatch.setattr(files_store, "_store", None)
