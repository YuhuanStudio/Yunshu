"""Legacy function calls and custom chat tools through the real route (CPU)."""

import json

import pytest

from tests.support.wire_harness import Script, install


def _frames(response):
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("call", [None, "auto", {"name": "weather"}])
def test_legacy_function_round_trip(monkeypatch, stream, call):
    text = '<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>'
    client, engine = install(monkeypatch, Script(pieces=[text[:30], text[30:]]))
    payload = {
        "model": "scripted",
        "messages": [{"role": "user", "content": "weather?"}],
        "functions": [
            {
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            }
        ],
        "stream": stream,
    }
    if call is not None:
        payload["function_call"] = call
    r = client.post("/v1/chat/completions", json=payload)
    assert r.status_code == 200, r.text
    frames = _frames(r) if stream else [r.json()]
    choices = [c for f in frames for c in f["choices"]]
    assert choices[-1]["finish_reason"] == "function_call"
    name, arguments = "", ""
    for c in choices:
        msg = c.get("delta", c.get("message"))
        assert "tool_calls" not in msg
        fn = msg.get("function_call") or {}
        name += fn.get("name", "")
        arguments += fn.get("arguments", "")
    assert name == "weather"
    assert json.loads(arguments) == {"city": "Paris"}
    assert engine.calls


@pytest.mark.parametrize("stream", [False, True])
def test_custom_chat_input_is_raw_and_history_is_preserved(monkeypatch, stream):
    raw = 'print("你好")\npath = "C:\\tmp"'
    args = json.dumps({"input": raw}, ensure_ascii=False)
    text = (
        "<tool_call>"
        + json.dumps(
            {"name": "code", "arguments": json.loads(args)}, ensure_ascii=False
        )
        + "</tool_call>"
    )
    client, engine = install(
        monkeypatch, Script(pieces=[text[i : i + 7] for i in range(0, len(text), 7)])
    )
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "scripted",
            "stream": stream,
            "tools": [
                {
                    "type": "custom",
                    "custom": {"name": "code", "format": {"type": "text"}},
                }
            ],
            "tool_choice": {"type": "custom", "custom": {"name": "code"}},
            "messages": [
                {"role": "user", "content": "run it"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_old",
                            "type": "custom",
                            "custom": {"name": "code", "input": raw},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_old", "content": "ok"},
                {"role": "user", "content": "again"},
            ],
        },
    )
    assert r.status_code == 200, r.text
    frames = _frames(r) if stream else [r.json()]
    calls = [
        tc
        for f in frames
        for c in f["choices"]
        for tc in c.get("delta", c.get("message", {})).get("tool_calls", [])
    ]
    assert len(calls) == 1
    assert calls[0]["type"] == "custom"
    assert calls[0]["custom"] == {"name": "code", "input": raw}
    assert "function" not in calls[0]
    messages = engine.calls[0].get("prompt") or engine.calls[0].get("messages")
    prior = next(m for m in messages if m.get("tool_calls"))
    assert json.loads(prior["tool_calls"][0]["function"]["arguments"]) == {"input": raw}


def test_legacy_history_and_named_refusals():
    from pydantic import ValidationError

    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
    from yunshu_gateway.wire.parsers.openai_messages import extract_messages

    base = {
        "model": "m",
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "function_call": {"name": "f", "arguments": "{}"}},
            {"role": "function", "name": "f", "content": "ok"},
        ],
    }
    req = ChatCompletionRequest(**base)
    msgs = extract_messages(req.messages)
    assert msgs[1]["tool_calls"][0]["id"] == msgs[2]["tool_call_id"]
    assert msgs[2]["role"] == "tool"
    for fields, name in [
        ({"function_call": "required"}, "function_call"),
        (
            {
                "tools": [
                    {
                        "type": "custom",
                        "custom": {"name": "x", "format": {"type": "grammar"}},
                    }
                ]
            },
            "tools.custom.format",
        ),
    ]:
        with pytest.raises(ValidationError, match=name):
            ChatCompletionRequest(**base, **fields)


@pytest.mark.parametrize("legacy", [False, True])
def test_stored_stream_preserves_outward_tool_dialect(monkeypatch, legacy):
    text = '<tool_call>{"name":"code","arguments":{"input":"print(1)"}}</tool_call>'
    client, _ = install(monkeypatch, Script(pieces=[text[:25], text[25:]]))
    declaration = (
        {"functions": [{"name": "code"}]}
        if legacy
        else {"tools": [{"type": "custom", "custom": {"name": "code"}}]}
    )
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "scripted",
            "stream": True,
            "stream_options": {"include_usage": True},
            "store": True,
            "messages": [{"role": "user", "content": "go"}],
            **declaration,
        },
    )
    assert r.status_code == 200, r.text
    frames = _frames(r)
    stored = client.get("/v1/chat/completions/" + frames[0]["id"])
    assert stored.status_code == 200, stored.text
    msg = stored.json()["choices"][0]["message"]
    if legacy:
        assert msg["function_call"]["name"] == "code"
        assert "tool_calls" not in msg
    else:
        assert msg["tool_calls"][0]["custom"] == {"name": "code", "input": "print(1)"}
        assert "function" not in msg["tool_calls"][0]


@pytest.mark.parametrize("stream", [False, True])
def test_malformed_custom_input_is_a_structured_error(monkeypatch, stream):
    text = '<tool_call>{"name":"code","arguments":{"input":123}}</tool_call>'
    client, _ = install(monkeypatch, Script(pieces=[text]))
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "stream": stream,
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "custom", "custom": {"name": "code"}}],
        },
    )
    if stream:
        assert r.status_code == 200
        assert _frames(r)[-1]["error"]["type"] == "invalid_structured_output"
        assert r.text.rstrip().endswith("data: [DONE]")
    else:
        assert r.status_code == 422, r.text
        assert r.json()["error"]["type"] == "invalid_structured_output"


def test_custom_metadata_stays_out_of_engine_tool_definitions():
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "go"}],
        tools=[{"type": "custom", "custom": {"name": "code"}}],
    )
    assert req.tools[0].custom == {"name": "code"}
    assert "custom" not in req.tools[0].model_dump()


@pytest.mark.parametrize("stream", [False, True])
def test_custom_adaptation_preserves_engine_error_kind(monkeypatch, stream):
    client, _ = install(monkeypatch, Script(pieces=["x"], error_after=0))
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "stream": stream,
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "custom", "custom": {"name": "code"}}],
        },
    )
    if stream:
        assert r.status_code == 200
        error = next(f["error"] for f in _frames(r) if "error" in f)
    else:
        assert r.status_code == 500, r.text
        error = r.json()["error"]
    assert error["type"] != "invalid_structured_output"


@pytest.mark.parametrize("call", [{}, None, {"arguments": "{}"}, "bad", 1])
def test_malformed_legacy_history_is_absent_or_named_400(monkeypatch, call):
    client, _ = install(monkeypatch, Script(pieces=["ok"]))
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [
                {"role": "assistant", "content": "hi", "function_call": call},
                {"role": "user", "content": "go"},
            ],
        },
    )
    assert r.status_code == (200 if call in ({}, None) else 400), r.text
    if r.status_code == 400:
        assert "function_call" in r.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("call", ["auto", {"name": "old"}])
def test_modern_tools_win_over_legacy_declarations(monkeypatch, stream, call):
    client, _ = install(
        monkeypatch,
        Script(pieces=['<tool_call>{"name":"modern","arguments":{}}</tool_call>']),
    )
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "stream": stream,
            "messages": [{"role": "user", "content": "go"}],
            "functions": [{"name": "old"}],
            "function_call": call,
            "tools": [{"type": "unknown", "function": {"name": "modern"}}],
        },
    )
    assert r.status_code == 200, r.text
    frames = _frames(r) if stream else [r.json()]
    choices = [c for f in frames for c in f["choices"]]
    assert choices[-1]["finish_reason"] == "tool_calls"
    calls = [
        tc
        for c in choices
        for tc in c.get("delta", c.get("message", {})).get("tool_calls", [])
    ]
    assert any(tc.get("function", {}).get("name") == "modern" for tc in calls)


def test_modern_history_wins_and_missing_legacy_result_name_is_inferred():
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    req = ChatCompletionRequest(
        model="m",
        messages=[
            {
                "role": "assistant",
                "tool_calls": [{"id": "arbitrary_id", "function": {"name": "modern"}}],
                "function_call": "bad",
            },
            {"role": "function", "content": "ok"},
            {"role": "user", "content": "go"},
        ],
    )
    assert req.messages[0].tool_calls[0].function.name == "modern"
    assert req.messages[1].name == "modern"
    assert req.messages[1].tool_call_id == "arbitrary_id"


def test_legacy_result_without_a_preceding_name_is_400(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["ok"]))
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [
                {"role": "function", "content": "ok"},
                {"role": "user", "content": "go"},
            ],
        },
    )
    assert r.status_code == 400, r.text
    assert "messages.name" in r.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_stored_input_keeps_original_tool_dialect(monkeypatch, stream, custom):
    client, _ = install(monkeypatch, Script(pieces=["ok"]))
    if custom:
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "old",
                        "type": "custom",
                        "custom": {"name": "code", "input": 'print("你好")'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "old", "content": "ok"},
        ]
    else:
        messages = [
            {"role": "assistant", "function_call": {"name": "code", "arguments": "{}"}},
            {"role": "function", "content": "ok"},
        ]
    messages.append({"role": "user", "content": "go"})
    r = client.post(
        "/v1/chat/completions",
        json={"model": "m", "stream": stream, "store": True, "messages": messages},
    )
    assert r.status_code == 200, r.text
    cid = _frames(r)[0]["id"] if stream else r.json()["id"]
    stored = client.get("/v1/chat/completions/" + cid + "/messages")
    assert stored.status_code == 200, stored.text
    assert [
        {k: v for k, v in m.items() if k not in ("id", "content_parts")}
        for m in stored.json()["data"]
    ] == messages


@pytest.mark.parametrize("call", [{}, None])
def test_empty_legacy_request_call_is_absent(call):
    from yunshu_gateway.chat_tool_compat import ToolDialect
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "go"}], function_call=call
    )
    assert req.tool_choice is None
    assert req.parallel_tool_calls is True
    assert not ToolDialect(req).legacy


def test_stored_input_snapshot_is_private():
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "go"}], store=True
    )
    assert req._input_messages == [{"role": "user", "content": "go"}]
    assert "_input_messages" not in req.model_dump()
    assert (
        "_input_messages" not in ChatCompletionRequest.model_json_schema()["properties"]
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"functions": 5},
        {"tool_choice": {"type": "custom", "custom": "x"}},
        {"messages": [{"role": "assistant", "content": "", "tool_calls": 5}]},
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "a", "type": "custom", "custom": "x"}],
                }
            ]
        },
    ],
    ids=["functions", "choice", "calls", "custom-call"],
)
def test_a_field_of_another_type_is_a_400_and_no_500(monkeypatch, extra):
    client, _ = install(monkeypatch, Script(pieces=["ok"]))
    body = {"model": "m", "messages": [{"role": "user", "content": "x"}], **extra}
    if "messages" in extra:
        body["messages"] = [*extra["messages"], {"role": "user", "content": "x"}]
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 400, (r.status_code, r.text[:200])
    assert r.json()["error"]["message"]
