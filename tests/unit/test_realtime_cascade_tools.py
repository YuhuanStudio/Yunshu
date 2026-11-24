"""Realtime cascade path must give declared tools / tool_choice to the text model."""

from __future__ import annotations

from yunshu_gateway.realtime import response_omni, response_text


def test_with_tools_system_prepends_tool_prompt():
    tools = [{"type": "function", "name": "get_w", "description": "weather"}]
    out = response_omni._with_tools_system([{"role": "user", "content": "hi"}], tools)
    assert out[0]["role"] == "system" and "get_w" in out[0]["content"]
    assert out[1] == {"role": "user", "content": "hi"}


def test_with_tools_system_joins_the_existing_system_turn():
    # chat templates take one system turn, at the start
    tools = [{"type": "function", "name": "get_w"}]
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]
    out = response_omni._with_tools_system(msgs, tools)
    assert [m["role"] for m in out] == ["system", "user"]
    assert out[0]["content"].startswith("Be brief.") and "get_w" in out[0]["content"]


def test_with_tools_system_honors_tool_choice_and_empty():
    msgs = [{"role": "user", "content": "hi"}]
    assert response_omni._with_tools_system(msgs, []) == msgs
    t = [{"type": "function", "name": "f"}]
    out = response_omni._with_tools_system(msgs, t, "required")
    assert "MUST call" in out[0]["content"]


def test_native_tool_shapes():
    tools = [
        {
            "type": "function",
            "name": "get_w",
            "description": "d",
            "parameters": {"type": "object"},
        }
    ]
    assert response_text._chat_tools(tools) == [
        {
            "type": "function",
            "function": {
                "name": "get_w",
                "description": "d",
                "parameters": {"type": "object"},
            },
        }
    ]
    assert response_text._chat_tool_choice({"type": "function", "name": "get_w"}) == {
        "type": "function",
        "function": {"name": "get_w"},
    }
    assert response_text._chat_tool_choice("required") == "required"
