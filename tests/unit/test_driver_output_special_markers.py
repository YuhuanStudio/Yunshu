"""Row 66: the round driver's output text never carries chat special-token markers.

The fast path stripped ``<|im_end|>`` / ``<|endoftext|>`` / ``<|end|>`` from output text
(``_clean_special_tokens``). The driver streams ``detokenizer.last_segment``, which keeps those
strings when the model emits them as non-stop tokens. Fakes only: no weights, no MLX thread.
"""

from __future__ import annotations

from types import SimpleNamespace

from tests.support.async_events import drain
from yunshu_engine.batch_runner import RunStats
from yunshu_engine.engine import Engine


class _Detok:
    """Mimics mlx-lm's streaming detokenizer: each token's text, special strings included."""

    def __init__(self, pieces):
        self._pieces = pieces
        self.last_segment = ""

    def reset(self):
        self.last_segment = ""

    def add_token(self, token):
        self.last_segment = self._pieces[token]

    def finalize(self):
        self.last_segment = ""


class _Batch:
    def __init__(self, tokens):
        self._tokens = tokens

    async def aiter_tokens(self, input_ids, **kwargs):
        for token in self._tokens:
            yield token


def _engine(monkeypatch, tokens, pieces):
    eng = Engine.__new__(Engine)
    eng._tokenizer = SimpleNamespace(detokenizer=_Detok(pieces))
    eng._batch_runner = _Batch(tokens)
    eng._model = None
    monkeypatch.setattr(eng, "_get_eos_ids", lambda: [2], raising=False)
    monkeypatch.setattr(
        eng, "_reasoning_markers", lambda: (None, None, "", "", False), raising=False
    )
    monkeypatch.setattr(eng, "_tool_guide", lambda spec, open_: None, raising=False)
    monkeypatch.setattr(eng, "_generation_suppress_ids", lambda: [], raising=False)
    return eng


def _run(eng):
    events = eng._runner_events_impl(
        [1, 2, 3],
        max_tokens=16,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        seed=None,
        stop=None,
        stop_token_ids=None,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        logit_bias=None,
        json_schema=None,
        enable_thinking=False,
        thinking_budget=None,
        cancel_event=None,
        stats=RunStats(),
    )
    return "".join(event[0] for event in drain(events))


def test_a_non_stop_special_marker_is_not_shown_as_text(monkeypatch):
    pieces = {5: "Hi", 7: "<|im_end|>", 8: " there", 2: ""}
    eng = _engine(monkeypatch, tokens=[5, 7, 8, 2], pieces=pieces)
    assert _run(eng) == "Hi there"


def test_each_fast_path_marker_is_stripped(monkeypatch):
    pieces = {5: "A", 7: "<|endoftext|>", 8: "B", 9: "<|end|>", 10: "C", 2: ""}
    eng = _engine(monkeypatch, tokens=[5, 7, 8, 9, 10, 2], pieces=pieces)
    assert _run(eng) == "ABC"
