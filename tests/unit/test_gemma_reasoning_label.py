"""Gemma's optional thought label is exact and independent of tokenizer chunking.

vLLM gemma4_reasoning_parser.py strips only ``thought\\n``; a divergent
prefix must be released in full. A terminal partial prefix is real text.
"""

import pytest

from tests.support.reasoning_engine import runner_events, split_events
from yunshu_engine.reasoning_parser import get_reasoning_parser


@pytest.mark.parametrize(
    "body", ["short", "thoughtful", "thou", "thought\n", "thought\n思考😀"]
)
def test_every_byte_cut_preserves_the_reasoning(body):
    raw = body.encode()
    expected = body.removeprefix("thought\n")
    for cut in range(len(raw) + 1):
        pieces = ["<|channel>", raw[:cut], raw[cut:], "<channel|>", "answer"]
        assert split_events(runner_events(pieces)) == (expected, "answer"), cut
    parsed = get_reasoning_parser("gemma-4-e4b-it").parse(
        "<|channel>" + body + "<channel|>answer"
    )
    assert (parsed.reasoning or "", parsed.content) == (expected, "answer")


@pytest.mark.parametrize("body", ["short", "thou", "thoughtful", "thought\n思考😀"])
def test_length_inside_the_label_or_body_stays_reasoning(body):
    pieces = ["<|channel>", body]
    assert split_events(runner_events(pieces, max_tokens=2)) == (
        body.removeprefix("thought\n"),
        "",
    )


def test_an_implicit_tool_boundary_flushes_a_partial_label_as_reasoning():
    assert split_events(
        runner_events(["<|channel>", "thou", "<tool_call>", "body"], tools=True)
    ) == ("thou", "<tool_call>body")


def test_a_label_completed_in_the_terminal_detokenizer_flush_is_still_a_label():
    assert split_events(
        runner_events(["<|channel>", "thought"], max_tokens=2, final_tail=b"\n")
    ) == ("", "")
