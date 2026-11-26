"""A reasoning tag token (<think>, </think>) is a generated token: its logprob is reported (one entry per generated token).

27B returned 47 logprobs for usage.completion_tokens 48, 510 for 512 and 4094 for 4096: the stream swallowed the logprob of the two tag
tokens, which only switch the reasoning state and show no text. Fakes only: no weights.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.support.async_events import drain
from yunshu_engine.batch_runner import RunStats
from yunshu_engine.engine import Engine

THINK, END = 10, 13
PIECES = {10: "<think>", 5: "a", 13: "</think>", 7: "b", 8: "c", 2: ""}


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
        for n, t in enumerate(self.tokens):
            stats.last_logprob = {
                "token_id": t,
                "logprob": -float(n),
                "top_logprobs": [],
            }
            yield t


def _events(monkeypatch, tokens, max_tokens=16, logprobs=True):
    eng = Engine.__new__(Engine)
    eng._tokenizer = SimpleNamespace(detokenizer=_Detok())
    eng._batch_runner = _Batch(tokens)
    eng._model = None
    monkeypatch.setattr(eng, "_get_eos_ids", lambda: [2], raising=False)
    monkeypatch.setattr(
        eng,
        "_reasoning_markers",
        lambda: (THINK, END, "<think>", "</think>", False),
        raising=False,
    )
    monkeypatch.setattr(eng, "_tool_guide", lambda spec, open_: None, raising=False)
    monkeypatch.setattr(eng, "_generation_suppress_ids", lambda: [], raising=False)
    return drain(
        eng._runner_events_impl(
            [1, 2, 3], max_tokens=max_tokens, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=None, stop=None, stop_token_ids=None,
            repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0, logit_bias=None, json_schema=None, enable_thinking=True,
            thinking_budget=None, cancel_event=None, stats=RunStats(), logprobs=logprobs,
        )
    )  # fmt: skip


@pytest.mark.parametrize(
    "tokens", [[10, 5, 13, 7, 8, 2], [5, 10, 7, 13, 8, 2], [10, 5, 7, 13]]
)
def test_every_generated_token_has_a_logprob_including_the_reasoning_tags(
    monkeypatch, tokens
):
    ev = _events(monkeypatch, tokens, max_tokens=len(tokens) + 4)
    reported = [e[5]["token_id"] for e in ev if e[5] is not None]
    assert reported == tokens, f"tokens {tokens} but logprobs for {reported}"


def test_the_length_limit_on_a_tag_token_still_reports_it(monkeypatch):
    ev = _events(monkeypatch, [5, 7, 13], max_tokens=3)
    assert [e[5]["token_id"] for e in ev if e[5] is not None] == [5, 7, 13]


def test_without_logprobs_the_tags_stay_silent(monkeypatch):
    ev = _events(monkeypatch, [10, 5, 13, 7, 2], logprobs=False)
    assert all(e[5] is None for e in ev)
    assert [e[0] for e in ev if e[0]] == ["a", "b"]  # no extra text events for the tags


def test_the_tag_entry_carries_its_real_token_string_and_the_api_count_matches(
    monkeypatch,
):
    """sum(len(logprobs)) == the generated tokens, and the tag's entry names the token ("<think>") with its top_logprobs, as any other token."""
    from tests.support.completion_fold import fold_logprobs

    tokens = [10, 5, 13, 7, 2]
    ev = _events(monkeypatch, tokens, max_tokens=16)
    entries = []
    for e in ev:
        if e[5] is not None:
            entries.append(
                {
                    **e[5],
                    "top_logprobs": [
                        {"token_id": e[5]["token_id"], "logprob": e[5]["logprob"]}
                    ],
                }
            )
    tok = SimpleNamespace(decode=lambda ids: PIECES[ids[0]])
    out = fold_logprobs({"logprobs": entries}, tok, top_logprobs=1)
    assert out["tokens"] == ["<think>", "a", "</think>", "b", ""]
    assert len(out["token_logprobs"]) == len(tokens)  # == usage.completion_tokens
    assert out["top_logprobs"][0] == {"<think>": entries[0]["logprob"]}
