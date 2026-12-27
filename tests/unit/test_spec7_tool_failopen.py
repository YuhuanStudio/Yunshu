"""SPEC-7 B2: a tool call cut off before its arguments is dropped, never emitted with empty arguments."""

from __future__ import annotations

import pytest

from tests.support.wire_harness import Script, install
from yunshu_engine.tool_format import HERMES, parse_tool_output

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {"name": "ping", "parameters": {"type": "object"}},
    },
]
CUT = '<tool_call>\n{"name": "get_weather", "argum'


def test_cut_call_with_required_params_is_not_a_call():
    calls, text = parse_tool_output(CUT, [HERMES], TOOLS)
    assert calls == []
    assert "get_weather" not in text  # markup never reaches the content


def test_name_only_call_for_a_parameterless_tool_still_parses():
    calls, _ = parse_tool_output(
        '<tool_call>\n{"name": "ping"}\n</tool_call>', [HERMES], TOOLS
    )
    assert [c["name"] for c in calls] == ["ping"]


@pytest.mark.parametrize("stream", [False, True])
def test_cut_call_over_chat_has_no_tool_calls(monkeypatch, stream):
    client, _ = install(monkeypatch, Script(pieces=[CUT]))
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "w"}],
            "tools": TOOLS,
            "stream": stream,
        },
    )
    assert r.status_code == 200
    if stream:
        assert '"tool_calls"' not in r.text  # it is text, as in vLLM
        assert '"finish_reason": "stop"' in r.text
    else:
        assert not r.json()["choices"][0]["message"].get("tool_calls")
