"""Histories as agents and converters send them: earlier thinking and Anthropic-style tool blocks in ``content``
become the fields the chat template reads; a user's unknown part is still refused."""

import pytest
from pydantic import ValidationError

from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
from yunshu_gateway.wire.parsers.openai_messages import extract_messages
from yunshu_gateway.wire.parsers.responses import ResponsesRequest
from yunshu_gateway.wire.parsers.responses_messages import convert_to_messages

_TEXT = {"type": "text", "text": "Done."}


def _chat(*messages) -> list[dict]:
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}, *messages]
    )
    return extract_messages(req.messages)[1:]


@pytest.mark.parametrize(
    "part",
    [
        {"type": "thinking", "thinking": "plan", "signature": "s"},  # Anthropic, LiteLLM
        {"type": "thinking", "thinking": [{"type": "text", "text": "plan"}]},  # Mistral
        {"type": "reasoning", "text": "plan"},  # Vercel AI SDK (opencode, Cline)
        {"type": "reasoning", "reasoning": "plan"},  # LangChain
        {"type": "reasoning_text", "text": "plan"},  # Responses
        {"type": "reasoning_content", "reasoning_content": {"text": "plan"}},  # Bedrock
    ],
)  # fmt: skip
def test_earlier_thinking_is_the_message_s_reasoning(part):
    (got,) = _chat({"role": "assistant", "content": [part, _TEXT]})
    assert got["reasoning_content"] == "plan"
    assert got["content"] == "Done."


def test_the_message_s_own_reasoning_wins_and_redacted_thinking_is_left_out():
    (got,) = _chat(
        {
            "role": "assistant",
            "reasoning_content": "mine",
            "content": [
                {"type": "thinking", "thinking": "theirs"},
                {"type": "redacted_thinking", "data": "x"},
                _TEXT,
            ],
        }
    )
    assert got["reasoning_content"] == "mine" and got["content"] == "Done."


def test_tool_blocks_become_calls_and_tool_messages():
    use = {"type": "tool_use", "id": "t1", "name": "read", "input": {"path": "a"}}
    call = {
        "id": "t1",
        "type": "function",
        "function": {"name": "read", "arguments": '{"path": "a"}'},
    }
    got = _chat(
        {"role": "assistant", "content": [use], "tool_calls": [call]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "body"},
                _TEXT,
            ],
        },
    )
    assert [m["role"] for m in got] == ["assistant", "tool", "user"]
    assert len(got[0]["tool_calls"]) == 1 and got[0]["content"] == ""
    assert got[1]["tool_call_id"] == "t1" and got[1]["content"] == "body"
    assert got[2]["content"] == "Done."
    (only,) = _chat({"role": "assistant", "content": [use]})
    assert only["tool_calls"] == [call]


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "content": [{"type": "thinking", "thinking": "x"}]},
        {"role": "user", "content": [{"type": "input_hologram"}]},
        {"role": "assistant", "content": [{"type": "input_hologram"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "name": "no id"}]},
    ],
)
def test_what_has_no_clear_meaning_is_still_refused(message):
    with pytest.raises(ValidationError, match="content part type"):
        _chat(message)


def test_responses_history_the_same():
    req = ResponsesRequest(
        model="m",
        input=[
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "reasoning_text", "text": "plan"},
                    {"type": "output_text", "text": "Done."},
                    {"type": "tool_use", "id": "t1", "name": "read", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "body"}
                ],
            },
        ],
    )
    got = convert_to_messages(req)
    assert [m["role"] for m in got] == ["user", "assistant", "tool"]
    assert got[1]["reasoning_content"] == "plan" and got[1]["content"] == "Done."
    assert got[1]["tool_calls"][0]["function"]["name"] == "read"
    assert got[2]["content"] == "body"
