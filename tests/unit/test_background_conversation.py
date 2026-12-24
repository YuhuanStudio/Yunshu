"""A ``background`` response with ``conversation``: the reply is in the conversation when the response reads as ended,
exactly once, and a failed or cancelled reply is not in it."""

from __future__ import annotations

import threading
import time

import pytest

from tests.support.wire_harness import Script, install
from yunshu_gateway import stored_responses

_TOOL = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}


def _run(monkeypatch, script, *, stream=False, cancel=False, **body):
    """(final stored status, conversation items oldest first) of one background turn."""
    stored_responses.clear_stored_responses()
    c, _ = install(monkeypatch, script)
    with c:
        cid = c.post("/v1/conversations", json={}).json()["id"]
        answered: list = []
        turn = threading.Thread(
            target=lambda: answered.append(
                c.post(
                    "/v1/responses",
                    json={
                        "model": "m",
                        "input": "hi",
                        "conversation": cid,
                        "background": True,
                        "stream": stream,
                        **body,
                    },
                )
            )
        )
        turn.start()
        # a streamed answer only returns when it ended, so the id is read from the store
        deadline = time.monotonic() + 10
        while not stored_responses._response_store:
            assert time.monotonic() < deadline and turn.is_alive() or answered
            time.sleep(0.01)
        rid = next(iter(stored_responses._response_store))
        if cancel:
            assert c.post(f"/v1/responses/{rid}/cancel").status_code == 200
        turn.join(20)
        assert answered and answered[0].status_code == 200, answered
        deadline = time.monotonic() + 10
        while True:
            status = c.get(f"/v1/responses/{rid}").json()["status"]
            if status not in ("queued", "in_progress"):
                break
            assert time.monotonic() < deadline, status
            time.sleep(0.02)
        if cancel:
            time.sleep(0.5)  # the runner winds down after the cancel answered
        items = c.get(f"/v1/conversations/{cid}/items", params={"order": "asc"}).json()[
            "data"
        ]
    return status, [(i["type"], i.get("role")) for i in items]


@pytest.mark.parametrize("stream", [False, True])
def test_a_completed_reply_is_in_the_conversation_once(monkeypatch, stream):
    status, items = _run(monkeypatch, Script(pieces=["a", "b"]), stream=stream)
    assert status == "completed"
    assert items == [("message", "user"), ("message", "assistant")]


@pytest.mark.parametrize("stream", [False, True])
def test_an_incomplete_reply_is_in_the_conversation(monkeypatch, stream):
    script = Script(pieces=["a", "b"], finish_reason="length")
    status, items = _run(monkeypatch, script, stream=stream)
    assert status == "incomplete"
    assert items == [("message", "user"), ("message", "assistant")]


def test_a_tool_call_is_in_the_conversation(monkeypatch):
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    status, items = _run(monkeypatch, Script(pieces=[call]), tools=[_TOOL])
    assert status == "completed"
    assert [t for t, _ in items].count("function_call") == 1
    assert items[0] == ("message", "user")


@pytest.mark.parametrize("stream", [False, True])
def test_a_failed_reply_is_not_in_the_conversation(monkeypatch, stream):
    script = Script(pieces=["a", "b"], error_after=1)
    status, items = _run(monkeypatch, script, stream=stream)
    assert status == "failed"
    assert ("message", "assistant") not in items


@pytest.mark.parametrize("stream", [False, True])
def test_a_cancelled_reply_is_not_in_the_conversation(monkeypatch, stream):
    script = Script(pieces=["a"] * 60, delay=0.05)
    status, items = _run(monkeypatch, script, stream=stream, cancel=True)
    assert status == "cancelled"
    assert ("message", "assistant") not in items


@pytest.mark.parametrize("stream", [False, True])
def test_a_background_reply_says_it_is_one(monkeypatch, stream):
    stored_responses.clear_stored_responses()
    c, _ = install(monkeypatch, Script(pieces=["a"]))
    with c:
        r = c.post(
            "/v1/responses",
            json={"model": "m", "input": "hi", "background": True, "stream": stream},
        )
        if stream:
            assert (
                '"background": false' not in r.text and '"background": true' in r.text
            )
        rid = next(iter(stored_responses._response_store))
        deadline = time.monotonic() + 10
        while True:
            got = c.get(f"/v1/responses/{rid}").json()
            if got["status"] not in ("queued", "in_progress"):
                break
            assert time.monotonic() < deadline
            time.sleep(0.02)
    assert got["background"] is True
