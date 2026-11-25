"""MS-082: tools combined with structured output is a 400 on every protocol (the schema mask would drop the call)."""

from __future__ import annotations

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


def test_tools_with_a_schema_are_a_400_on_every_protocol(monkeypatch):
    cases = {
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
    for name, (path, body) in cases.items():
        for stream in (
            (False, True) if name in ("chat", "responses", "anthropic") else (False,)
        ):
            client, _ = install(monkeypatch, Script(pieces=[CALL]))
            extra = {"stream": True} if stream else {}
            r = client.post(path, json={"model": "m", **body, **extra})
            assert r.status_code == 400, (name, stream, r.status_code, r.text[:200])
            assert "cannot be combined" in r.text, (name, r.text[:200])


def test_tool_choice_none_keeps_the_schema(monkeypatch):
    from yunshu_gateway.wire.parsers.tool_schema import tools_conflict_with_schema

    assert not tools_conflict_with_schema([FN], "none", SCHEMA)
    assert not tools_conflict_with_schema([FN], {"type": "none"}, SCHEMA)
    assert not tools_conflict_with_schema(None, "auto", SCHEMA)
    assert tools_conflict_with_schema([FN], None, SCHEMA)
