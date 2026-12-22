"""A tool call echoed by Claude Code is rendered as the model wrote it (B-016)."""

import json

from yunshu_gateway import tool_echo
from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
from yunshu_gateway.wire.parsers.anthropic_messages import convert_messages

# the shapes measured from Claude Code by scripts/research/agent_compat/echo_shapes.py
SENT = {"file_path": "/x/a.py", "old_string": "a  \nb ", "new_string": "c"}
ECHOED = {
    "replace_all": False,
    "file_path": "/x/a.py",
    "old_string": "a\nb",
    "new_string": "c",
}


def _arguments(tool_id, echoed):
    req = AnthropicMessagesRequest(
        model="m",
        max_tokens=1,
        messages=[
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": tool_id, "name": "Edit", "input": echoed}
                ],
            },
        ],
    )
    converted, _ = convert_messages(req.messages)
    return converted[-1]["tool_calls"][0]["function"]["arguments"]


def test_echo_of_a_remembered_call_renders_the_generated_text():
    raw = json.dumps(SENT)
    tool_echo.remember("toolu_a", raw)
    assert _arguments("toolu_a", ECHOED) == raw


def test_a_real_change_or_an_unknown_call_is_left_as_sent():
    tool_echo.remember("toolu_b", json.dumps(SENT))
    for echoed in (
        dict(ECHOED, new_string="d"),
        dict(ECHOED, replace_all=True),
        {k: v for k, v in ECHOED.items() if k != "new_string"},
        dict(SENT, old_string="a b"),
    ):
        assert json.loads(_arguments("toolu_b", echoed)) == echoed
    assert json.loads(_arguments("toolu_unknown", ECHOED)) == ECHOED


def test_memory_is_bounded(monkeypatch):
    monkeypatch.setattr(tool_echo, "MAX_CALLS", 2)
    for i in range(4):
        tool_echo.remember(f"toolu_bound{i}", '{"a": 1}')
    assert tool_echo.restore("toolu_bound0", {"a": 1}) is None
    assert tool_echo.restore("toolu_bound3", {"a": 1}) == '{"a": 1}'


def test_the_encoder_remembers_what_it_sends():
    from types import SimpleNamespace

    from yunshu_gateway.wire.encoders.anthropic import AnthropicEncoder

    encoder = AnthropicEncoder.__new__(AnthropicEncoder)
    encoder.text_open = False
    encoder.block_index = 0
    encoder._chunk = 8
    events = encoder._tool_use(SimpleNamespace(name="Edit", arguments=json.dumps(SENT)))
    tool_id = events[0]["content_block"]["id"]
    assert tool_echo.restore(tool_id, ECHOED) == json.dumps(SENT)
