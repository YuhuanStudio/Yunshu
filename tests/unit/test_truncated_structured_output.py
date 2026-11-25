"""MS-082 / audit A003: a structured-output reply cut by max_tokens is reported as truncated on every protocol
(finish_reason length / status incomplete / stop_reason max_tokens), never as a finished valid document."""

from __future__ import annotations

import json

from tests.support.wire_harness import Script, install

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
CUT = ['{"a": "hel', "lo wor"]  # not a complete JSON document


def _post(monkeypatch, path, body):
    client, _ = install(monkeypatch, Script(pieces=CUT, finish_reason="length"))
    r = client.post(path, json=body)
    assert r.status_code == 200, r.text
    return r


def test_chat_length_cut_json_is_finish_reason_length(monkeypatch):
    r = _post(
        monkeypatch,
        "/v1/chat/completions",
        {
            "model": "m",
            "max_tokens": 2,
            "messages": [{"role": "user", "content": "x"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": SCHEMA},
            },
        },
    )
    ch = r.json()["choices"][0]
    assert ch["finish_reason"] == "length"
    try:
        json.loads(ch["message"]["content"])
    except ValueError:
        pass
    else:
        raise AssertionError("scripted cut text unexpectedly parses")


def test_responses_length_cut_json_is_incomplete(monkeypatch):
    r = _post(
        monkeypatch,
        "/v1/responses",
        {
            "model": "m",
            "input": "x",
            "max_output_tokens": 16,
            "text": {"format": {"type": "json_schema", "name": "x", "schema": SCHEMA}},
        },
    )
    body = r.json()
    assert body["status"] == "incomplete"
    assert body["incomplete_details"]["reason"] == "max_output_tokens"


def test_messages_length_cut_json_is_max_tokens(monkeypatch):
    r = _post(
        monkeypatch,
        "/v1/messages",
        {
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "x"}],
            "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
        },
    )
    assert r.json()["stop_reason"] == "max_tokens"


def test_constraint_init_failure_is_an_error_not_an_unconstrained_run():
    """A004: a grammar that cannot be built raises; it is never answered by generating without the constraint."""
    import pytest

    from tests.support.wire_harness import ScriptedEngine

    eng = ScriptedEngine(Script())
    with pytest.raises(ValueError, match="Grammar constraint initialization failed"):
        eng._build_text_constraint({"type": "regex", "pattern": "("})
