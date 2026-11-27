"""MS-076: Responses edge behaviour on the scripted engine (each case was reported as a bug; these pin the contract)."""

from __future__ import annotations

import json

from tests.support.wire_harness import Script, install


def _events(text):
    return [
        json.loads(b.split("data: ", 1)[1])
        for b in text.split("\n\n")
        if b.startswith("event:") and "data: {" in b
    ]


def _post(monkeypatch, script, stream, **body):
    client, _ = install(monkeypatch, script)
    return client.post(
        "/v1/responses", json={"model": "m", "input": "hi", "stream": stream, **body}
    )


def test_forced_builtin_tool_choice_never_ends_as_a_completed_message(monkeypatch):
    body = {"tools": [{"type": "web_search"}], "tool_choice": {"type": "web_search"}}
    r = _post(monkeypatch, Script(pieces=["hello"]), True, **body)
    assert _events(r.text)[-1]["type"] == "response.failed"
    assert (
        _post(monkeypatch, Script(pieces=["hello"]), False, **body).json()["status"]
        == "failed"
    )


def test_engine_abort_without_a_client_cancel_is_a_failure_on_both_modes(monkeypatch):
    script = Script(pieces=["a", "b"], finish_reason="abort")
    last = _events(_post(monkeypatch, script, True).text)[-1]
    assert last["type"] == "response.failed"
    assert last["response"]["status"] == "failed"
    assert last["response"]["error"]["code"] == "server_error"
    body = _post(monkeypatch, script, False).json()
    assert body["status"] == "failed" and body["error"]["code"] == "server_error"
    assert "incomplete_details" not in body


def test_length_cut_is_still_incomplete_with_the_spec_reason(monkeypatch):
    script = Script(pieces=["a", "b"], finish_reason="length")
    body = _post(monkeypatch, script, False).json()
    assert body["status"] == "incomplete"
    assert body["incomplete_details"] == {"reason": "max_output_tokens"}


def test_overlong_prompt_is_context_length_exceeded_never_internal_error(monkeypatch):
    from yunshu_engine.memory_admission import PromptTooLongError

    for stream in (True, False):
        client, eng = install(monkeypatch, Script())

        async def refuse(**kw):
            raise PromptTooLongError(500, 100)
            yield

        monkeypatch.setattr(eng, "generate_stream", refuse)
        r = client.post(
            "/v1/responses", json={"model": "m", "input": "hi", "stream": stream}
        )
        if stream and r.status_code == 200:
            last = _events(r.text)[-1]
            assert last["type"] == "response.failed"
            assert last["response"]["error"]["code"] == "context_length_exceeded"
        else:
            assert r.status_code == 400, r.text
            assert r.json()["error"]["code"] == "context_length_exceeded"


def test_unknown_previous_response_id_is_a_typed_404_before_any_stream(monkeypatch):
    for stream in (True, False):
        r = _post(monkeypatch, Script(), stream, previous_response_id="resp_nope")
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "previous_response_not_found"


def test_stream_engine_failure_is_a_failed_event_not_a_dropped_stream(monkeypatch):
    r = _post(monkeypatch, Script(pieces=["a", "b"], error_after=1), True)
    assert r.status_code == 200 and _events(r.text)[-1]["type"] == "response.failed"


def test_prefill_wait_is_filled_with_in_progress_events_not_silence(monkeypatch):
    # A long prefill (Codex waits ~60 s for the first token) must show real response.in_progress
    # traffic with rising sequence numbers before the first delta, not just SSE comments.
    from yunshu_gateway import streaming

    real = streaming.with_sse_keepalive

    def fast(gen, **kw):
        return real(gen, **{**kw, "interval": 0.05, "disconnect_poll": 0.05})

    monkeypatch.setattr(streaming, "with_sse_keepalive", fast)
    r = _post(monkeypatch, Script(pieces=["a"], delay=0.5), True)
    evs = _events(r.text)
    kinds = [e["type"] for e in evs]
    first_delta = kinds.index("response.output_text.delta")
    waits = [e for e in evs[:first_delta] if e["type"] == "response.in_progress"]
    assert len(waits) >= 3  # the start frame plus at least two keep-alive status events
    seqs = [e["sequence_number"] for e in waits]
    assert seqs == sorted(set(seqs))


def test_chained_stream_engine_failure_ends_response_failed_not_internal_error(
    monkeypatch,
):
    # previous_response_id chain: the predecessor is stored, the follow-up stream fails in the engine.
    client, _ = install(monkeypatch, Script(pieces=["a"]))
    first = client.post(
        "/v1/responses", json={"model": "m", "input": "hi", "store": True}
    )
    assert first.status_code == 200, first.text
    client, _ = install(monkeypatch, Script(pieces=["a", "b"], error_after=1))
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": "again",
            "stream": True,
            "previous_response_id": first.json()["id"],
        },
    )
    assert r.status_code == 200, r.text
    last = _events(r.text)[-1]
    assert last["type"] == "response.failed"
    assert last["response"]["error"]["code"] != "internal_error"
