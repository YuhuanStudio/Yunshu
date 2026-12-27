"""A family name never preopens a thought: the rendered prompt decides."""

import pytest

from tests.support.reasoning_engine import runner_events, split_events

MODELS = [
    "DeepSeek-R1",
    "DeepSeek-V3",
    "DeepSeek-V3.1",
    "Kimi-K2-Instruct",
    "Kimi-K2.6",
    "MiniMax-M2",
    "MiniMax-M3",
]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("enabled", [True, None, False])
@pytest.mark.parametrize("after_tool", [False, True])
def test_plain_reply_without_prompt_opening_is_an_answer(model, enabled, after_tool):
    raw = "Hello there 思考😀 STOPignored".encode()
    for cut in range(len(raw) + 1):
        events = runner_events(
            [raw[:cut], raw[cut:]],
            model=model,
            opening="<think>",
            closing="</think>",
            channel=False,
            enable_thinking=enabled,
            # An earlier closing tag is followed by a tool-result body, rather
            # than whitespace. It must not enable implicit thinking again.
            prompt_ids=[1, 11, 10000] if after_tool else [1],
            stop=["STOP"],
        )
        assert split_events(events) == ("", "Hello there 思考😀 "), (cut, events)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("enabled", [True, None, False])
def test_a_prompt_opening_keeps_an_unclosed_truncated_thought(model, enabled):
    events = runner_events(
        ["思考", "😀"],
        model=model,
        opening="<think>",
        closing="</think>",
        channel=False,
        enable_thinking=enabled,
        preopened=True,
        max_tokens=2,
    )
    assert split_events(events) == ("思考😀", "")


@pytest.mark.parametrize("model", MODELS)
def test_generated_opening_is_required_when_the_prompt_did_not_open(model):
    events = runner_events(
        ["<think>", "plan", "</think>", "answer"],
        model=model,
        opening="<think>",
        closing="</think>",
        channel=False,
    )
    assert split_events(events) == ("plan", "answer")
