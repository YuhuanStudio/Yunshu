"""Once a named format's leading thought closes, later markers belong to the answer.

This follows vLLM BaseThinkingReasoningParser's post-end streaming branch.
Unknown generic formats keep the separately tested legacy multi-cycle behavior.
"""

import pytest

from tests.support.reasoning_engine import runner_events, split_events
from yunshu_engine.reasoning_parser import get_reasoning_parser

FORMATS = [
    ("Qwen3.8-27B", "<think>", "</think>", False),
    ("DeepSeek-R1", "<think>", "</think>", False),
    ("Kimi-K2.6", "<think>", "</think>", False),
    ("MiniMax-M2", "<think>", "</think>", False),
    ("GLM-5.3", "<think>", "</think>", False),
    ("phi-4", "<think>", "</think>", False),
    ("llama-3", "<think>", "</think>", False),
    ("internvl-3", "<think>", "</think>", False),
]


@pytest.mark.parametrize("model,opening,closing,channel", FORMATS)
@pytest.mark.parametrize("prefix", [True, False])
def test_answer_examples_preserve_marker_bytes(
    model, opening, closing, channel, prefix
):
    thought = "plan"
    answer = (
        "Example: `" + opening + "思考😀" + closing + "`\n```\n" + opening + "\n```"
    )
    parser = get_reasoning_parser(model)
    text = opening + ("thought\n" if channel else "") + thought + closing + answer
    pieces = (
        [opening, ("thought\n" if channel else "") + thought, closing] if prefix else []
    )
    # Feed quoted markers as special ids as well as ordinary decoded text: after
    # the answer starts both representations must be preserved exactly.
    pieces += ["Example: `", opening, "思考😀", closing, "`\n```\n", opening, "\n```"]
    expected = (thought if prefix else "", answer)
    assert (
        split_events(
            runner_events(
                pieces,
                model=model,
                opening=opening,
                closing=closing,
                channel=channel,
                enable_thinking=prefix,
            )
        )
        == expected
    )
    parsed = parser.parse(text if prefix else answer)
    assert (parsed.reasoning or "", parsed.content) == expected


CONTROL_FORMATS = [
    ("gemma-4-e4b-it", "<|channel>", "<channel|>", True),
    ("Magistral-mistral", "[THINK]", "[/THINK]", False),
    ("command-r", "<|START_THINKING|>", "<|END_THINKING|>", False),
]


@pytest.mark.parametrize("model,opening,closing,channel", CONTROL_FORMATS)
@pytest.mark.parametrize("code", [False, True])
def test_control_tokens_after_visible_text_still_delimit_thoughts(
    model, opening, closing, channel, code
):
    prefix, suffix = ("```\n", "\n```") if code else ("before", "after")
    raw = "私😀".encode()
    for cut in range(len(raw) + 1):
        pieces = [prefix, opening]
        if channel:
            pieces += ["thought\n"]
        pieces += [raw[:cut], raw[cut:], closing, suffix]
        assert split_events(
            runner_events(
                pieces,
                model=model,
                opening=opening,
                closing=closing,
                channel=channel,
            )
        ) == ("私😀", prefix + suffix)
    parsed = get_reasoning_parser(model).parse(
        prefix + opening + ("thought\n" if channel else "") + "私😀" + closing + suffix
    )
    assert (parsed.reasoning, parsed.content) == ("私😀", (prefix + suffix).strip())


@pytest.mark.parametrize("model,opening,closing,channel", CONTROL_FORMATS)
def test_stray_control_close_is_hidden_after_an_answer(
    model, opening, closing, channel
):
    assert split_events(
        runner_events(
            ["before", closing, "after"],
            model=model,
            opening=opening,
            closing=closing,
            channel=channel,
        )
    ) == ("", "beforeafter")
