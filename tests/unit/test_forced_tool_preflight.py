"""Forced-tool compilation failures are HTTP errors before streaming headers."""

import json
from types import SimpleNamespace

import pytest

from tests.support.wire_harness import Script, install
from yunshu_engine import tool_call_grammar as tcg


@pytest.mark.parametrize("choice", ["required", {"name": "run"}])
def test_uncompiled_forced_grammar_rejected(choice):
    with pytest.raises(ValueError, match="Cannot guarantee forced tool_choice"):
        tcg.require_tool_grammar(None, choice)
    assert tcg.require_tool_grammar(None, "auto") is None


def test_preflight_caches_and_rejects_unsupported_markers(monkeypatch):
    class Tokenizer:
        def __len__(self):
            return 100

    eng = SimpleNamespace(_tokenizer=Tokenizer())

    def compile_(*a, **k):
        return None

    monkeypatch.setattr(tcg, "compile_tool_grammar", compile_)
    with pytest.raises(ValueError, match="multi-token markers"):
        tcg.validate_forced_tools(eng, [{"name": "run"}], "required")
    assert len(eng._tool_grammars) == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "path,body",
    [
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "run"}],
                "tools": [
                    {"type": "function", "function": {"name": "run", "parameters": {}}}
                ],
                "tool_choice": "required",
            },
        ),
        (
            "/v1/responses",
            {
                "input": "run",
                "tools": [{"type": "function", "name": "run", "parameters": {}}],
                "tool_choice": "required",
            },
        ),
        (
            "/v1/messages",
            {
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "run"}],
                "tools": [{"name": "run", "input_schema": {}}],
                "tool_choice": {"type": "any"},
            },
        ),
    ],
)
def test_dialects_reject_before_generation(monkeypatch, stream, path, body):
    client, eng = install(monkeypatch, Script(pieces=["text"]))

    def reject(*args):
        raise ValueError("Cannot guarantee forced tool_choice: recursive schema")

    monkeypatch.setattr(eng, "validate_forced_tools", reject)
    response = client.post(path, json={"model": "scripted", "stream": stream, **body})
    assert response.status_code == 400, response.text
    assert "Cannot guarantee forced tool_choice" in response.text
    assert not eng.calls


@pytest.mark.parametrize(
    "tool,choice,args,call_type",
    [
        (
            {"type": "local_shell"},
            {"type": "local_shell"},
            {"command": ["pwd"]},
            "local_shell_call",
        ),
        (
            {"type": "computer"},
            {"type": "computer"},
            {"actions": [{"type": "screenshot"}]},
            "computer_call",
        ),
        (
            {"type": "function", "name": "run", "parameters": {"type": "object"}},
            {"type": "function", "name": "run"},
            {},
            "function_call",
        ),
        (
            {"type": "tool_search", "execution": "client"},
            {"type": "tool_search"},
            {"query": "files"},
            "tool_search_call",
        ),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_forced_builtin_responses_call_is_one_client_call(
    monkeypatch, tool, choice, args, call_type, stream
):
    body = json.dumps({"name": tool.get("name") or tool["type"], "arguments": args})
    text = "<tool_call>\n" + body + "\n</tool_call>"
    client, eng = install(monkeypatch, Script(pieces=[text]))
    response = client.post(
        "/v1/responses",
        json={
            "model": "scripted",
            "input": "Use the tool.",
            "tools": [tool],
            "tool_choice": choice,
            "max_output_tokens": 64,
            "stream": stream,
        },
    )
    assert response.status_code == 200, response.text
    if stream:
        events = [
            json.loads(line[len("data: ") :])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        output = [e for e in events if e["type"] == "response.completed"][-1][
            "response"
        ]["output"]
    else:
        output = response.json()["output"]
    calls = [item["type"] for item in output if item["type"] != "message"]
    assert calls == [call_type], output
    assert "tool_call" not in json.dumps(output), output
