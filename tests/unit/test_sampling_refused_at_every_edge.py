"""A sampling value the sampler cannot use is refused where the request enters, in every dialect.

The HTTP dialects parse into a request model that declares the ranges, so pydantic refuses an
impossible value and the caller gets a 400 naming the field. Two dialects do not parse: MCP
``generate`` reads a JSON object and a realtime ``session.update`` reads a dict, and both used to hand
whatever they were given straight to the engine — a ``temperature`` of 50, a ``top_p`` of -1 or a
``min_p`` of 9 was accepted and spent inside a generation step. They now ask the questions the HTTP
model asks, out of the same declaration.

A dialect that does not define a field drops it and says nothing; that is not an impossible value
being honoured, so the guard rows only cover the fields each dialect declares. Every row goes through
the real app with a scripted engine.
"""

from __future__ import annotations

import pytest

from tests.support.wire_harness import Script, install

_MSGS = [{"role": "user", "content": "hi"}]

# values no sampler can use: below zero, or past the range the sampler reads
IMPOSSIBLE = {
    "temperature": 50.0,
    "top_p": -1.0,
    "min_p": 9.0,
    "repetition_penalty": 40.0,
    "frequency_penalty": 9.0,
    "presence_penalty": 9.0,
    "xtc_probability": 4.0,
    "xtc_threshold": 3.0,
    "top_n_sigma": 20.0,
    "dry_multiplier": -1.0,
    "dry_base": 0.5,
    "mirostat_tau": 0.0,
}

_ALL = tuple(IMPOSSIBLE)
# what the Ollama dialect reads inside ``options`` (its own name for repetition_penalty is not one of
# these, and the Gemini dialect spells some fields camelCase and drops the rest)
_OLLAMA = (
    "temperature",
    "top_p",
    "min_p",
    "frequency_penalty",
    "presence_penalty",
    "mirostat_tau",
)
_GEMINI = (
    "temperature",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "dry_multiplier",
    "dry_base",
    "mirostat_tau",
)

DIALECTS = (
    ("openai-chat", "/v1/chat/completions", _ALL),
    ("openai-completions", "/v1/completions", _ALL),
    ("responses", "/v1/responses", _ALL),
    ("anthropic", "/v1/messages", tuple(f for f in _ALL if f != "top_n_sigma")),
    ("ollama-chat", "/api/chat", _OLLAMA),
    ("ollama-generate", "/api/generate", _OLLAMA),
    ("gemini", "/v1beta/models/scripted:generateContent", _GEMINI),
)

# the fields MCP ``generate`` and a realtime session read for themselves
_READ = (
    "temperature",
    "top_p",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
)


def _body(path: str, field: str, value: object) -> dict:
    if path == "/v1/chat/completions":
        return {"model": "scripted", "messages": _MSGS, field: value}
    if path == "/v1/completions":
        return {"model": "scripted", "prompt": "hi", field: value}
    if path == "/v1/responses":
        return {"model": "scripted", "input": "hi", field: value}
    if path == "/v1/messages":
        return {"model": "scripted", "max_tokens": 8, "messages": _MSGS, field: value}
    if path.startswith("/api/"):
        base: dict = {"model": "scripted", "options": {field: value}}
        if path == "/api/chat":
            base["messages"] = _MSGS
        else:
            base["prompt"] = "hi"
        return base
    return {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "generationConfig": {field: value},
    }


@pytest.mark.parametrize(
    ("path", "fields"), [(d[1], d[2]) for d in DIALECTS], ids=[d[0] for d in DIALECTS]
)
def test_a_dialect_that_declares_it_refuses_it_by_name(
    monkeypatch, path: str, fields: tuple
) -> None:
    client, engine = install(monkeypatch, Script())
    for field in fields:
        before = len(engine.calls)
        resp = client.post(path, json=_body(path, field, IMPOSSIBLE[field]))
        assert resp.status_code == 400, (
            f"{field}={IMPOSSIBLE[field]!r} -> {resp.status_code}: {resp.text[:200]}"
        )
        assert field in resp.text, f"{field} not named: {resp.text[:200]}"
        assert len(engine.calls) == before, f"a refused {field} still generated"


@pytest.mark.parametrize("field", _READ)
def test_mcp_generate_refuses_it_by_name(monkeypatch, field: str) -> None:
    """MCP is JSON-RPC: the refusal is an INVALID_PARAMS error naming the field, not a generation."""
    client, engine = install(monkeypatch, Script())
    resp = client.post(
        "/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "generate",
                "arguments": {"messages": _MSGS, field: IMPOSSIBLE[field]},
            },
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "error" in body, f"the tool generated anyway: {body}"
    assert body["error"]["code"] == -32602, body
    assert field in body["error"]["message"], body
    assert body["id"] == 7, body
    assert engine.calls == [], f"the refused value reached the engine: {engine.calls}"


@pytest.mark.parametrize("field", _READ)
def test_a_realtime_session_refuses_it_by_name(monkeypatch, field: str) -> None:
    """A session that cannot take the value is told which field, and the connection goes on."""
    client, engine = install(monkeypatch, Script())
    with client.websocket_connect("/v1/realtime") as ws:
        created = ws.receive_json()
        assert created["type"] == "session.created", created
        ws.send_json({"type": "session.update", "session": {field: IMPOSSIBLE[field]}})
        errors, updated = [], None
        for _ in range(6):
            event = ws.receive_json()
            if event["type"] == "error":
                errors.append(event)
            elif event["type"] == "session.updated":
                updated = event
                break
    assert updated is not None, f"the session never answered: {errors}"
    assert errors, f"{field}={IMPOSSIBLE[field]!r} was accepted without a word"
    assert any(
        e["error"].get("code") == "invalid_value"
        and field in e["error"].get("message", "")
        for e in errors
    ), errors
    if (
        field in updated["session"]
    ):  # the ones the session reports keep the value they had
        assert updated["session"][field] == created["session"][field], updated[
            "session"
        ]
    assert engine.calls == []


def test_a_realtime_session_still_checks_the_samplers_it_reuses(monkeypatch) -> None:
    """The session's own extra samplers keep their bounds: they were checked before, and stay so."""
    client, _ = install(monkeypatch, Script())
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_json({"type": "session.update", "session": {"dry_multiplier": -1.0}})
        errors = []
        for _ in range(6):
            event = ws.receive_json()
            if event["type"] == "error":
                errors.append(event)
            elif event["type"] == "session.updated":
                break
    assert any("dry_multiplier" in e["error"].get("message", "") for e in errors), (
        errors
    )


def test_a_real_value_still_reaches_the_engine(monkeypatch) -> None:
    """The check refuses the impossible, not the merely unusual."""
    client, engine = install(monkeypatch, Script())
    resp = client.post(
        "/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "generate",
                "arguments": {
                    "messages": _MSGS,
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "top_k": 40,
                    "min_p": 0.05,
                },
            },
        },
    )
    assert resp.json()["result"]["isError"] is False, resp.text
    assert len(engine.calls) == 1, engine.calls
    kw = engine.calls[0]
    assert (kw["temperature"], kw["top_p"], kw["top_k"], kw["min_p"]) == (
        0.3,
        0.9,
        40,
        0.05,
    )
