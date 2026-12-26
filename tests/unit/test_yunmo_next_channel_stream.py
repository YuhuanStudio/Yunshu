"""Yunmo-Next's Harmony-style channel headers in the event loop: the protocol tokens are swallowed, ``analysis`` is reasoning and
``final`` the answer, whether the generation prompt opened the analysis channel or the model opens each channel itself."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.async_events import agen, drain  # noqa: E402
from yunshu_engine.engine import Engine  # noqa: E402

START, CHANNEL, MESSAGE, END, EOS = 10, 11, 12, 13, 15
ANALYSIS, FINAL, ASSISTANT = 30, 31, 32
WORDS = {
    20: "work ",
    21: "it out",
    23: "Hello",
    24: " there",
    ANALYSIS: "analysis",
    FINAL: "final",
    ASSISTANT: "assistant",
}
FRAME = (
    START,
    CHANNEL,
    MESSAGE,
    END,
    {"analysis": "reasoning_content", "final": "content"},
)


class Detok:
    last_segment = ""

    def reset(self):
        pass

    def add_token(self, t):
        self.last_segment = WORDS.get(t, "")

    def finalize(self):
        self.last_segment = ""


class Tok:
    detokenizer = Detok()

    def decode(self, ids):
        return "".join(WORDS.get(int(i), "") for i in ids)


def _events(prompt, tokens, stop=None):
    @agen
    def aiter_tokens(ids, **kw):
        yield from tokens

    eng = SimpleNamespace(
        _tokenizer=Tok(),
        _config={},
        _batch_runner=SimpleNamespace(aiter_tokens=aiter_tokens),
        _get_eos_ids=lambda: [EOS],
        _generation_suppress_ids=lambda: [],
        _reasoning_markers=lambda: (None, None, "<think>", "</think>", False),
        _channel_framing=FRAME,
        _tool_call_marker_id=lambda: None,
        _tool_guide=lambda spec, in_think: None,
        _build_text_constraint=lambda schema: None,
    )
    return drain(
        Engine._runner_events_impl(
            eng,
            mx.array(prompt),
            max_tokens=50,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            seed=None,
            stop=stop,
            stop_token_ids=None,
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            logit_bias=None,
            json_schema=None,
            enable_thinking=True,
            thinking_budget=None,
            cancel_event=None,
            stats=SimpleNamespace(finish_reason=None, stop_string_hit=False),
        )
    )


def _by_state(events):
    out = {"reasoning": "", "normal": ""}
    for text, _tok, state, *_ in events:
        out[state] += text
    return out


def test_prompt_opened_analysis_then_final_channel():
    prompt = [1, START, ASSISTANT, CHANNEL, ANALYSIS, MESSAGE]
    tokens = [20, 21, END, START, ASSISTANT, CHANNEL, FINAL, MESSAGE, 23, 24, EOS]
    assert _by_state(_events(prompt, tokens)) == {
        "reasoning": "work it out",
        "normal": "Hello there",
    }


def test_final_prompt_gives_plain_answer():
    prompt = [1, START, ASSISTANT, CHANNEL, FINAL, MESSAGE]
    assert _by_state(_events(prompt, [23, 24, EOS])) == {
        "reasoning": "",
        "normal": "Hello there",
    }


def test_model_opens_both_channels_itself():
    prompt = [1, 2]
    tokens = [
        START,
        ASSISTANT,
        CHANNEL,
        ANALYSIS,
        MESSAGE,
        20,
        END,
        START,
        ASSISTANT,
        CHANNEL,
        FINAL,
        MESSAGE,
        23,
        EOS,
    ]
    assert _by_state(_events(prompt, tokens)) == {
        "reasoning": "work ",
        "normal": "Hello",
    }


def test_no_protocol_text_reaches_either_state():
    prompt = [1, START, ASSISTANT, CHANNEL, ANALYSIS, MESSAGE]
    tokens = [20, END, START, ASSISTANT, CHANNEL, FINAL, MESSAGE, 23, EOS]
    got = _by_state(_events(prompt, tokens))
    for word in ("analysis", "final", "assistant"):
        assert word not in got["reasoning"] + got["normal"]


# B-592, gpt-oss: the commentary channel carries the tool call, whose header the tool parser reads
COMMENTARY, TO_AFTER, TO_ROLE, ARGS, CALL = 40, 41, 42, 43, 14
WORDS.update(
    {
        START: "<|start|>",
        CHANNEL: "<|channel|>",
        MESSAGE: "<|message|>",
        COMMENTARY: "commentary",
        TO_AFTER: " to=functions.f",
        TO_ROLE: " to=functions.f",
        ARGS: '{"a":1}',
        CALL: "<|call|>",
    }
)
GPT_OSS = (START, CHANNEL, MESSAGE, END, {**FRAME[4], "commentary": "content"})


def _oss(prompt, tokens):
    global FRAME
    kept, FRAME = FRAME, GPT_OSS
    try:
        return _by_state(_events(prompt, tokens))
    finally:
        FRAME = kept


@pytest.mark.parametrize(
    "call",
    [
        [CHANNEL, COMMENTARY, TO_AFTER, MESSAGE, ARGS],
        [TO_ROLE, CHANNEL, COMMENTARY, MESSAGE, ARGS],
    ],
)
def test_a_tool_call_keeps_the_header_its_parser_reads(call):
    prompt = [1, START, ASSISTANT]
    analysis = [CHANNEL, ANALYSIS, MESSAGE, 20, END, START, ASSISTANT]
    got = _oss(prompt, [*analysis, *call, CALL, EOS])
    assert got["reasoning"] == "work "
    assert "to=functions.f" in got["normal"] and '{"a":1}' in got["normal"]
    assert "analysis" not in got["normal"]


def test_a_commentary_preamble_is_part_of_the_answer_without_its_header():
    prompt = [1, START, ASSISTANT]
    got = _oss(prompt, [CHANNEL, COMMENTARY, MESSAGE, 23, END, EOS])
    assert got == {"reasoning": "", "normal": "Hello"}
