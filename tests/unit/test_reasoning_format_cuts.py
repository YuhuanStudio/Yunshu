"""Reasoning boundaries across byte cuts in every locally observed format.

Markers are atomic tokenizer ids in generation. Every body byte cut (including
UTF-8) exercises the real driver. The route test separately cuts serialized
protocol bytes at every position, including inside marker examples and headers.
"""

import codecs

import pytest

from tests.support.reasoning_cases import TAG_FORMATS, prepare_case
from tests.support.reasoning_engine import runner_events, split_events
from tests.support.template_fixtures import FixtureTokenizer
from yunshu_engine import chat_profile, reasoning_parser

THOUGHT = "計画😀 CUT remains thought"
ANSWER = "答😀 example: `<think>code</think>`"


@pytest.mark.parametrize("model,opening,closing,channel", TAG_FORMATS)
@pytest.mark.parametrize("preopened", [False, True])
@pytest.mark.parametrize("scenario", ["answer", "stop", "length", "off", "tools"])
def test_every_body_byte_cut_matches_the_complete_split(
    monkeypatch, model, opening, closing, channel, preopened, scenario
):
    prepare_case(monkeypatch, model, opening, closing)
    parser = reasoning_parser.get_reasoning_parser(model)
    body = (("thought\n" if channel and not preopened else "") + THOUGHT).encode()
    answer = (
        '<tool_call>{"name":"f","arguments":{"x":"😀"}}</tool_call>'
        if scenario == "tools"
        else ANSWER
    )
    tail = answer + "CUTnever" if scenario == "stop" else answer
    expected = (THOUGHT, answer)
    if scenario == "off":
        expected = ("", answer)
    elif scenario == "length":
        expected = (THOUGHT, "")
    for raw, part in ((body, "thought"), (tail.encode(), "answer")):
        for cut in range(len(raw) + 1):
            thought_pieces = [raw[:cut], raw[cut:]] if part == "thought" else [body]
            answer_pieces = [raw[:cut], raw[cut:]] if part == "answer" else [tail]
            pieces = [] if preopened else [opening]
            pieces += thought_pieces
            if scenario == "off":
                pieces = answer_pieces
            elif scenario != "length":
                pieces += [closing, *answer_pieces]
            events = runner_events(
                pieces,
                model=model,
                opening=opening,
                closing=closing,
                channel=channel,
                preopened=preopened and scenario != "off",
                stop=["CUT"],
                tools=scenario == "tools",
                enable_thinking=scenario != "off",
                max_tokens=len(pieces) if scenario == "length" else None,
            )
            assert split_events(events) == expected, (part, cut, events)
    whole = (
        answer
        if scenario == "off"
        else ("" if preopened else opening + ("thought\n" if channel else "")) + THOUGHT
    )
    if scenario not in ("length", "off"):
        whole += closing + answer
    parsed = parser.parse(whole, prompt_opens_think=preopened and scenario != "off")
    assert (parsed.reasoning or "", parsed.content) == expected


@pytest.mark.parametrize("frame", ["harmony", "inkling"])
@pytest.mark.parametrize("preopened", [False, True])
def test_framed_protocols_match_on_every_body_byte_cut(monkeypatch, frame, preopened):
    if frame == "harmony":
        model = "gpt-oss-20b"
        opening, closing = "<unused-think>", "<unused-close>"
        head = ["<|channel|>", "analysis", "<|message|>"]
        tail = [
            "<|end|>",
            "<|start|>",
            "assistant",
            "<|channel|>",
            "final",
            "<|message|>",
            ANSWER,
            "<|return|>",
        ]
    else:
        model = "checkpoint-inkling"
        tok = FixtureTokenizer("inkling2")
        monkeypatch.setattr(reasoning_parser, "_CHECKPOINT", {})
        reasoning_parser.declare_reasoning_format(
            model, tok.chat_template, "inkling2_loop", profile=chat_profile.derive(tok)
        )
        opening, closing = "<|content_thinking|>", "<|end_message|>"
        head = ["<|message_model|>", opening]
        tail = [closing, "<|message_model|>", "<|content_text|>", ANSWER, closing]
    parser = reasoning_parser.get_reasoning_parser(model)
    raw = THOUGHT.encode()
    for cut in range(len(raw) + 1):
        pieces = ([] if preopened else head) + [raw[:cut], raw[cut:], *tail]
        got = split_events(
            runner_events(
                pieces,
                model=model,
                opening=opening,
                closing=closing,
                channel=False,
                preopened=preopened,
                frame=frame,
            )
        )
        assert got == (THOUGHT, ANSWER), cut
        decoder = codecs.getincrementaldecoder("utf-8")()
        text = "".join(
            decoder.decode(p if isinstance(p, bytes) else p.encode()) for p in pieces
        )
        parsed = parser.parse(text, prompt_opens_think=preopened)
        assert (parsed.reasoning, parsed.content) == got
