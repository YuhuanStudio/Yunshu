"""SPEC-11: tools and a response format together, on every protocol (the engine builds one `tool_calls | schema_reply`
grammar; the gateway must not 400 it, and must not validate a tool-call reply against the schema)."""

from __future__ import annotations

import json

from tests.support.wire_harness import Script, install

CALL = (
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
)
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
FN = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


def _cases():
    return {
        "chat": (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "w"}],
                "tools": [FN],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "x", "schema": SCHEMA},
                },
            },
        ),
        "responses": (
            "/v1/responses",
            {
                "input": "w",
                "tools": [
                    {
                        "type": "function",
                        "name": "get_weather",
                        "parameters": {"type": "object"},
                    }
                ],
                "text": {
                    "format": {"type": "json_schema", "name": "x", "schema": SCHEMA}
                },
            },
        ),
        "anthropic": (
            "/v1/messages",
            {
                "max_tokens": 50,
                "messages": [{"role": "user", "content": "w"}],
                "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
                "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
            },
        ),
        "gemini": (
            "/v1beta/models/m:generateContent",
            {
                "contents": [{"role": "user", "parts": [{"text": "w"}]}],
                "tools": [
                    {
                        "functionDeclarations": [
                            {"name": "get_weather", "parameters": {"type": "object"}}
                        ]
                    }
                ],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseSchema": {
                        "type": "object",
                        "properties": {"a": {"type": "string"}},
                    },
                },
            },
        ),
    }


FORCE = {
    "chat": {"tool_choice": "required"},
    "responses": {"tool_choice": "required"},
    "anthropic": {"tool_choice": {"type": "any"}},
    "gemini": {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}},
}


def _has_call(name, data):
    if name == "chat":
        return bool(data["choices"][0]["message"].get("tool_calls"))
    if name == "responses":
        return any(o["type"] == "function_call" for o in data["output"])
    if name == "anthropic":
        return any(b["type"] == "tool_use" for b in data["content"])
    parts = data["candidates"][0]["content"]["parts"]
    return any("functionCall" in p for p in parts)


def _text(name, data):
    if name == "chat":
        return data["choices"][0]["message"].get("content")
    if name == "responses":
        return "".join(
            c.get("text", "")
            for o in data["output"]
            if o["type"] == "message"
            for c in o["content"]
        )
    if name == "anthropic":
        return "".join(
            b.get("text", "") for b in data["content"] if b["type"] == "text"
        )
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def test_forced_tool_with_a_schema_is_a_tool_call_on_every_protocol(monkeypatch):
    for name, (path, body) in _cases().items():
        body = {**body, **FORCE[name]}
        client, _ = install(monkeypatch, Script(pieces=[CALL]))
        r = client.post(path, json={"model": "m", **body})
        assert r.status_code == 200, (name, r.status_code, r.text[:300])
        assert _has_call(name, r.json()), (name, r.text[:300])


def test_auto_with_a_schema_reply_is_valid_json_on_every_protocol(monkeypatch):
    for name, (path, body) in _cases().items():
        client, _ = install(monkeypatch, Script(pieces=['{"a": "hi"}']))
        r = client.post(path, json={"model": "m", **body})
        assert r.status_code == 200, (name, r.status_code, r.text[:300])
        data = r.json()
        assert not _has_call(name, data), name
        assert json.loads(_text(name, data)) == {"a": "hi"}, name


def test_auto_tool_call_is_not_validated_against_the_schema(monkeypatch):
    """The call text is not the schema's JSON: chat must answer the call, not a 422 validation error."""
    for stream in (False, True):
        path, body = _cases()["chat"]
        client, _ = install(monkeypatch, Script(pieces=[CALL]))
        r = client.post(
            path, json={"model": "m", **body, **({"stream": True} if stream else {})}
        )
        assert r.status_code == 200, (stream, r.status_code, r.text[:300])
        assert "get_weather" in r.text and "validation" not in r.text, r.text[:300]


def test_auto_tool_call_on_the_other_protocols(monkeypatch):
    for name in ("responses", "anthropic", "gemini"):
        path, body = _cases()[name]
        client, _ = install(monkeypatch, Script(pieces=[CALL]))
        r = client.post(path, json={"model": "m", **body})
        assert r.status_code == 200, (name, r.status_code, r.text[:300])
        assert _has_call(name, r.json()), (name, r.text[:300])


def test_inhouse_engine_keeps_the_400_with_a_reason(monkeypatch):
    from yunshu_engine import settings

    real = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda k, *a: "inhouse" if k == "YUNSHU_JSON_SCHEMA_ENGINE" else real(k, *a),
    )
    for name, (path, body) in _cases().items():
        client, _ = install(monkeypatch, Script(pieces=[CALL]))
        r = client.post(path, json={"model": "m", **body})
        assert r.status_code == 400, (name, r.status_code, r.text[:200])
        assert "in-house" in r.text, (name, r.text[:200])
        # a forced choice needs no union: the reply is the call
        client, _ = install(monkeypatch, Script(pieces=[CALL]))
        r = client.post(path, json={"model": "m", **body, **FORCE[name]})
        assert r.status_code == 200, (name, r.status_code, r.text[:200])


def test_tool_choice_none_keeps_the_schema(monkeypatch):
    from yunshu_gateway.wire.parsers.tool_schema import tools_conflict_with_schema

    assert not tools_conflict_with_schema([FN], "none", SCHEMA)
    assert not tools_conflict_with_schema([FN], {"type": "none"}, SCHEMA)
    assert not tools_conflict_with_schema(None, "auto", SCHEMA)
    assert not tools_conflict_with_schema([FN], None, SCHEMA)  # auto: the union
    assert not tools_conflict_with_schema([FN], "required", SCHEMA)  # forced: the call
    assert tools_conflict_with_schema([FN], None, {"type": "regex", "pattern": "a+"})
