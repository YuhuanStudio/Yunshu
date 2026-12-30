"""Each clause uses committed hidden rows and emits sound before the text finishes."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from tests.unit.test_minicpm_o_spoken import Bytes
from yunshu_engine.arch.minicpm_o.speaker import NativeTurn
from yunshu_engine.omni_speaker import WAIT_FOR_TEXT


class Head:
    def __init__(self):
        self.conditions = []
        self.closed = 0

    def reply(self):
        self.replies = getattr(self, "replies", 0) + 1
        return object()

    def room(self, state, words):
        return True

    def condition(self, ids, hidden, last):
        self.conditions.append(
            (ids.tolist(), hidden.tolist() if hidden is not None else [])
        )
        self.lasts = [*getattr(self, "lasts", []), last]
        return ids

    def tokens(self, condition, sampling, limit, state):
        self.states = {*getattr(self, "states", ()), id(state)}
        try:
            yield from range(min(limit, 26))
        finally:
            self.closed += 1


class Decoder:
    def __init__(self):
        self.calls = []

    def __call__(self, codes, final=False):
        self.calls.append((list(codes), final))
        return np.full(2, len(codes), dtype=np.float32)


def _drain(turn):
    out = []
    for _ in range(500):
        try:
            chunk = turn.audio()
        except StopIteration:
            return out
        if chunk is WAIT_FOR_TEXT:
            return out
        if chunk is not None:
            out.append(chunk)
    raise AssertionError("speech never yielded or finished")


def test_respelled_clauses_keep_original_hidden_positions_and_start_early():
    tok, head, decoder = Bytes("天空", "蓝色", "是"), Head(), Decoder()
    raw = "天空是藍色，hello `code()` world."
    turn = NativeTurn(tok, head, decoder, 100)
    first_sound = None
    for i, token in enumerate(tok.encode(raw)):
        turn.feed(token, mx.array([i], mx.float32))
        if _drain(turn) and first_sound is None:
            first_sound = i
    assert first_sound is not None and first_sound < len(tok.encode(raw)) - 1
    turn.finish(tok.encode(raw))
    _drain(turn)
    assert (
        "".join(tok.decode(ids) for ids, _ in head.conditions)
        == "天空是蓝色，hello  world."
    )
    original = tok.encode(raw)
    for ids, hiddens in head.conditions:
        for token, hidden in zip(ids, hiddens, strict=True):
            if token == tok.encode("蓝色")[0]:
                assert int(hidden[0]) == len(tok.encode("天空是藍色")) - 1
            assert 0 <= hidden[0] < len(original)
    # one reply, one memory; only its last piece is told that the text is over
    assert head.replies == 1 and len(head.states) == 1
    assert head.lasts == [False] * (len(head.lasts) - 1) + [True]
    assert all(len(codes) == 25 for codes, final in decoder.calls if not final)
    assert sum(final for _, final in decoder.calls) == 1


def test_empty_or_markup_only_turn_never_fabricates_silence():
    tok = Bytes()
    turn = NativeTurn(tok, Head(), Decoder(), 100)
    for i, token in enumerate(tok.encode("```python\nsecret()\n```")):
        turn.feed(token, mx.array([i]))
    turn.finish([])
    with pytest.raises(StopIteration):
        turn.audio()
    assert turn.decoder.calls == []


def test_cancel_closes_the_code_generator_and_drops_pending_hidden_rows():
    from yunshu_engine.round_driver.speech_tap import CommittedSpeechTap

    tok, head = Bytes(), Head()
    turn = NativeTurn(tok, head, Decoder(), 100)
    turn.tap = CommittedSpeechTap(turn.feed)
    for i, token in enumerate(tok.encode("Hello world! And")):
        turn.feed(token, mx.array([i]))
    turn.tap.stage(0, [123], mx.array([[1.0]]))
    assert turn.audio() is None  # a single speech-code step
    turn.close()
    assert head.closed == 1
    assert turn.hidden == [] and not turn.ready and turn.tap.feed is None
    assert turn.tap._pending == {}


def test_a_reply_is_thought_in_the_voice_it_is_said_in():
    """Without the recording at its head the model wrote well and the voice misread one sentence in three."""
    from pathlib import Path
    from types import SimpleNamespace

    from yunshu_engine.arch.minicpm_o.speaker import NativeSpeaker

    speaker = NativeSpeaker.__new__(NativeSpeaker)
    speaker.assets = SimpleNamespace(references={"zh": Path("/m/zh.wav")})
    seen = {}

    def served(conversation, images, audio, *rest, **kw):
        seen.update(conversation=conversation, audio=audio)
        return [1, 2], None, 0

    speaker.prepare_served, speaker.processor = served, None
    talk = [
        {"role": "system", "content": "Answer in rhymes."},
        {"role": "user", "content": [{"type": "audio", "audio": "/tmp/q.wav"}]},
    ]
    speaker.prepare(talk, voice="ZH")
    head, *rest = seen["conversation"]
    assert head["role"] == "system"
    kinds = [p["type"] for p in head["content"]]
    assert kinds[:3] == ["text", "input_audio", "text"]
    # the words the prompt builder gives a place to: with ``audio`` a clip had none and the request was refused
    assert [p["type"] for p in rest[0]["content"]] == ["input_audio"]
    from yunshu_engine.engine_prompt import _MEDIA_PARTS

    assert _MEDIA_PARTS["input_audio"] == "audio"
    assert head["content"][-1]["text"] == "Answer in rhymes."
    assert seen["audio"] == ["/m/zh.wav", "/tmp/q.wav"]  # in the order of the prompt
    speaker.prepare(talk, voice="nobody")
    assert seen["conversation"][0] == talk[0] and seen["audio"] == ["/tmp/q.wav"]
