"""A tool-search result on Messages names the tools it loaded (B-285)."""

from __future__ import annotations

from yunshu_gateway.wire.parsers.anthropic import AnthropicMessage
from yunshu_gateway.wire.parsers.anthropic_messages import convert_messages


def test_tool_references_reach_the_model_as_names():
    messages = [
        {"role": "user", "content": "read it"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {}}
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [
                        {"type": "tool_reference", "tool_name": "Read"},
                        {"type": "tool_reference", "tool_name": "Grep"},
                    ],
                }
            ],
        },
    ]
    converted, _files = convert_messages([AnthropicMessage(**m) for m in messages])
    [tool] = [m for m in converted if m["role"] == "tool"]
    assert tool["content"] == "Tools loaded: Read, Grep"
