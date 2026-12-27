"""One leading think block per turn for the Qwen family (SPEC-47 L121, omlx
6e7b5854/70317133 parity).

Qwen3.x/Qwen4 chat templates put the reasoning of a turn in one leading block:
a think tag later in the output is text the model wrote (code that handles such
tags), not a reasoning boundary. The policy applies to all three split surfaces:
the text parser (ReasoningParser.parse), the streaming splitter
(extract_thinking) and the engine's token state machine (_runner_events_impl).
Fakes only: no weights.
"""

from __future__ import annotations

from types import SimpleNamespace

from tests.support.async_events import drain
from yunshu_engine.batch_runner import RunStats
from yunshu_engine.engine import Engine

T = "<" + "think>"
C = "<" + "/think>"
THINK, END = 10, 13
PIECES = {10: T, 5: "a", 13: C, 7: "b", 8: "c", 2: ""}


class _Detok:
    last_segment = ""

    def reset(self):
        self.last_segment = ""

    def add_token(self, token):
        self.last_segment = PIECES[token]

    def finalize(self):
        self.last_segment = ""


class _Batch:
    def __init__(self, tokens):
        self.tokens = tokens

    async def aiter_tokens(self, input_ids, stats=None, **kwargs):
        for token in self.tokens:
            yield token


def _events(monkeypatch, tokens, model_path, input_ids=(1, 2, 3)):
    eng = Engine.__new__(Engine)
    eng._tokenizer = SimpleNamespace(detokenizer=_Detok())
    eng._batch_runner = _Batch(tokens)
    eng._model = None
    eng._model_path = model_path
    monkeypatch.setattr(eng, "_get_eos_ids", lambda: [2], raising=False)
    monkeypatch.setattr(
        eng, "_reasoning_markers", lambda: (THINK, END, T, C, False), raising=False
    )
    monkeypatch.setattr(eng, "_tool_guide", lambda spec, open_: None, raising=False)
    monkeypatch.setattr(eng, "_generation_suppress_ids", lambda: [], raising=False)
    return drain(
        eng._runner_events_impl(
            list(input_ids), max_tokens=len(tokens) + 4, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=None, stop=None, stop_token_ids=None,
            repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0, logit_bias=None, json_schema=None, enable_thinking=True,
            thinking_budget=None, cancel_event=None, stats=RunStats(), logprobs=False,
        )
    )  # fmt: skip


def _split(events):
    """(reasoning text, content text, thinking_tokens) from the event stream."""
    reasoning = "".join(e[0] for e in events if e[2] == "reasoning")
    content = "".join(e[0] for e in events if e[2] == "normal")
    thinking_tokens = events[-1][4] if events else 0
    return reasoning, content, thinking_tokens


class TestParserSurface:
    def test_answer_text_locks_the_block_like_the_engine(self):
        from yunshu_engine.reasoning_parser import get_reasoning_parser
        from yunshu_gateway.streaming import extract_thinking

        for answer in (
            f"Use `{T}plan{C}` to mark reasoning.",
            f"```python\npattern = '{T}.*?{C}'\n```",
            f"answer before {T}unclosed example",
        ):
            out = get_reasoning_parser("Qwen3.8-27B").parse(answer)
            assert (out.reasoning, out.content) == (None, answer)
            assert extract_thinking(answer, "Qwen3.8-27B") == ("", answer)

    def test_empty_block_does_not_trigger_a_second_generic_parse(self):
        from yunshu_gateway.streaming import extract_thinking

        answer = f"Use `{T}plan{C}` to mark reasoning."
        assert extract_thinking(f"{T}{C}" + answer, "Qwen3.8-27B") == (
            "",
            answer,
        )

    def test_plain_answer_whitespace_stays_verbatim(self):
        from yunshu_gateway.streaming import extract_thinking

        for model in ("Qwen3.8-27B", "gemma-4-e4b-it", "gpt-oss-20b", "MiniMax-M2"):
            answer = " \nAnswer with whitespace.\n  "
            assert extract_thinking(answer, model) == ("", answer)

    def test_quoted_tags_stay_in_the_answer_verbatim(self):
        from yunshu_engine.reasoning_parser import get_reasoning_parser

        answer = f"BEFORE\npattern = re.compile(r'{T}.*?{C}', re.S)\nAFTER"
        out = get_reasoning_parser("Qwen4-35B-A3B-oQ4e-mtp").parse(
            f"{T}\nplan\n{C}\n\n" + answer
        )
        assert out.reasoning == "plan"
        assert out.content == answer  # the quoted tags are answer text, verbatim

    def test_closing_only_then_quoted_tag_stays(self):
        from yunshu_engine.reasoning_parser import get_reasoning_parser

        out = get_reasoning_parser("Qwen3.5-9B").parse(f"plan{C} then code quoting {T}")
        assert out.reasoning == "plan"
        assert out.content == f"then code quoting {T}"  # content is stripped

    def test_generic_family_keeps_multi_cycle_and_strip(self):
        from yunshu_engine.reasoning_parser import get_reasoning_parser

        out = get_reasoning_parser("SomeModel").parse(f"r1{C}mid{C}tail")
        assert out.reasoning == "r1"
        assert out.content == "mid" + "tail"  # the generic strip still applies


class TestStreamingSplitterSurface:
    def test_extract_thinking_qwen_quoted_tags(self):
        from yunshu_gateway.streaming import extract_thinking

        answer = f"BEFORE\npattern = re.compile(r'{T}.*?{C}', re.S)\nAFTER"
        thinking, content = extract_thinking(
            f"{T}\nplan\n{C}\n\n" + answer, model_name="Qwen4-35B-A3B"
        )
        assert thinking == "plan"
        assert content == answer


class TestEngineTokenStateMachine:
    def test_quoted_tag_after_the_block_is_answer_text(self, monkeypatch):
        ev = _events(monkeypatch, [10, 5, 13, 8, 10, 7, 2], "Qwen4-35B-A3B-oQ4e-mtp")
        reasoning, content, thinking_tokens = _split(ev)
        assert reasoning == "a"
        assert content == "c" + T + "b"  # the quoted tag is delivered as content
        assert thinking_tokens == 1

    def test_content_text_locks_the_block(self, monkeypatch):
        # the answer started before any block: a later tag is text the model
        # wrote (the _text_seen rule of omlx's ThinkingParser)
        ev = _events(monkeypatch, [5, 10, 7, 13, 2], "Qwen4-35B-A3B-oQ4e-mtp")
        reasoning, content, thinking_tokens = _split(ev)
        assert reasoning == ""
        assert content == "a" + T + "b" + C
        assert thinking_tokens == 0

    def test_leading_block_still_reasoning(self, monkeypatch):
        ev = _events(monkeypatch, [10, 5, 13, 7, 2], "Qwen4-35B-A3B-oQ4e-mtp")
        reasoning, content, thinking_tokens = _split(ev)
        assert reasoning == "a"
        assert content == "b"
        assert thinking_tokens == 1

    def test_prompt_opened_block_then_quoted_tag(self, monkeypatch):
        ev = _events(
            monkeypatch, [5, 13, 8, 10, 7, 2], "Qwen4-35B-A3B", input_ids=[10, 5]
        )
        reasoning, content, thinking_tokens = _split(ev)
        assert reasoning == "a"
        assert content == "c" + T + "b"
        assert thinking_tokens == 1

    def test_other_families_keep_the_old_toggle(self, monkeypatch):
        ev = _events(monkeypatch, [5, 10, 7, 13, 2], "SomeModel")
        reasoning, content, thinking_tokens = _split(ev)
        assert reasoning == "b"  # the second block is still reasoning elsewhere
        assert content == "a"
        assert thinking_tokens == 1
