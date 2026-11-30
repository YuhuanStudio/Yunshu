"""A reply cut in the middle of its reasoning (max_tokens, stop, cancel) still delivers the reasoning text, for every reasoning format:
the text-level parsers (an unclosed open marker makes the rest reasoning) and the streaming event layer (engine state "reasoning")."""

import asyncio
from types import SimpleNamespace

import pytest

from yunshu_engine.reasoning_parser import get_reasoning_parser

CUT = "first thoughts, still thinking about"


@pytest.mark.parametrize(
    ("model", "opening"),
    [
        ("Qwen3.8-27B", "<think>"),
        ("deepseek-r1", "<think>"),
        ("GLM-5.3", "<think>"),
        ("gemma-4-e4b-it", "<start_think>"),
        ("gemma-4-e4b-it", "<|channel>thought\n"),
        ("gpt-oss-20b", "[REASONING]"),
        ("Mistral-Small", "[THINK]"),
        ("c4ai-command-r", "<|START_THINKING|>"),
    ],
)
def test_a_reply_cut_inside_the_reasoning_block_is_all_reasoning(model, opening):
    out = get_reasoning_parser(model).parse(opening + CUT)
    assert out.reasoning == CUT
    assert out.content == ""


def _out(text, state, finish=None, tokens=0):
    return SimpleNamespace(
        error=None,
        prompt_tokens=5,
        reasoning_tokens=tokens,
        cached_tokens=0,
        completion_tokens=tokens,
        current_state=state,
        token_text=text,
        finish_reason=finish,
        matched_stop=None,
        stopped_by_stop_sequence=False,
        logprobs=None,
    )


@pytest.mark.parametrize("finish", ["length", "stop", "cancel"])
def test_the_event_layer_streams_reasoning_and_ends_with_the_finish_event(finish):
    from yunshu_gateway.wire.pipeline import OutputEvents

    async def stream():
        for i, piece in enumerate(["The user ", "asks about ", "the sky"], start=1):
            yield _out(piece, "reasoning", tokens=i)
        yield _out("", "reasoning", finish=finish, tokens=3)

    async def run():
        return [ev async for ev in OutputEvents(stream())]

    events = asyncio.run(run())
    reasoning = [e for e in events if e.kind == "reasoning"]
    assert "".join(e.text for e in reasoning) == "The user asks about the sky"
    assert reasoning[-1].final and events[-1].final
    assert not [e for e in events if e.kind == "text" and e.text]
