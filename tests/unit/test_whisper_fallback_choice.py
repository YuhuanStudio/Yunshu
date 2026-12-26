"""SPEC-114: when a window's whole temperature ladder fails, the best try comes back, not the last one.

mlx-audio's ``decode_with_fallback`` returns the last decode it made: the T=1.0 sample, the least likely and
usually the longest of the ladder. faster-whisper (``faster_whisper/transcribe.py:1551-1556``) and whisper.cpp
return the try with the highest average log probability — faster-whisper first among the tries whose compression
ratio is below the threshold, and all of them only when none is. ``whisper_steps`` now does the same, by the same
text substitutions it uses for the stepped generator.

The stepped ``generate`` is driven here with its three rewritten helpers replaced (``_prepare_steps``,
``_detect_language_steps``, ``_decode_steps`` in the built function's own globals), so the real ladder code runs
over fake decode results: no model, no audio, no GPU.
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_audio.stt.models.whisper.decoding import DecodingResult  # noqa: E402

from yunshu_engine import stt_steps, whisper_steps  # noqa: E402

CR_T = 2.4
LP_T = -1.0
LADDER = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


class _Tok:
    eot = 50257
    timestamp_begin = 50363
    sot = 50258
    sot_sequence = (50258, 50359, 50362, 50358)
    sot_sequence_including_notimestamps = (50258, 50359, 50358)

    def encode(self, text):
        return [1, 2, 3]

    def decode(self, tokens, skip_special_tokens=False):
        return "fake text"


class _Model:
    is_multilingual = False
    dtype = mx.float32

    class dims:
        n_audio_ctx = 1500
        n_text_ctx = 448
        n_vocab = 51865

    def get_tokenizer(self, language=None, task=None):
        return _Tok()


def _result(cr: float, lp: float, token: int) -> DecodingResult:
    return DecodingResult(
        audio_features=None,
        language="en",
        tokens=[token],
        text="fake text",
        avg_logprob=lp,
        no_speech_prob=0.0,
        compression_ratio=cr,
        temperature=0.0,
    )


def _run(results: list[DecodingResult]) -> tuple[DecodingResult, list[float]]:
    """The stepped ``generate`` over ``results``, one per try, until the ladder ends or one passes."""
    built = whisper_steps._build()
    ns = built["generate"].__globals__
    tried: list[float] = []

    def prepare(model, audio):
        yield
        mel = mx.zeros((80, 3000), mx.float32)
        yield
        return mel, 3000

    def decode(model, segment, options, pacer, rng):
        i = len(tried)
        tried.append(float(options.temperature))
        yield
        return results[i]

    saved = {
        k: ns.get(k)
        for k in ("_prepare_steps", "_detect_language_steps", "_decode_steps")
    }
    ns["_prepare_steps"] = prepare
    ns["_detect_language_steps"] = lambda model, mel, language, pacer: "en"
    ns["_decode_steps"] = decode
    try:
        gen = built["generate"](
            _Model(),
            stt_steps.Pacer(0.0),
            whisper_steps.Rng(0),
            "fake.wav",
            return_timestamps=False,
        )
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                chosen = stop.value.segments[0]
                return chosen, tried
    finally:
        ns.update(saved)


def test_when_every_try_fails_the_best_below_the_ratio_comes_back():
    results = [
        _result(3.0, -0.5, 11),  # too repetitive
        _result(3.0, -0.6, 12),
        _result(1.2, -1.5, 13),  # below the ratio, logprob too low
        _result(2.0, -1.6, 14),  # below the ratio, logprob too low
        _result(2.5, -1.7, 15),  # too repetitive
        _result(2.6, -1.8, 16),
    ]
    chosen, tried = _run(results)
    assert tried == list(LADDER), "the ladder ran to its end"
    assert chosen["tokens"] == [13], (
        "the best avg logprob among the tries below the ratio"
    )


def test_when_every_try_is_above_the_ratio_the_best_of_all_comes_back():
    results = [
        _result(3.0, -2.0, 21),
        _result(3.1, -1.2, 22),  # the best of all six
        _result(3.2, -1.9, 23),
        _result(3.3, -2.1, 24),
        _result(3.4, -2.2, 25),
        _result(3.5, -2.3, 26),
    ]
    chosen, tried = _run(results)
    assert tried == list(LADDER)
    assert chosen["tokens"] == [22], "nothing is below the ratio: the best of every try"


def test_a_try_that_passes_ends_the_ladder_and_comes_back_unchanged():
    results = [
        _result(3.0, -0.5, 31),  # too repetitive: one more try
        _result(1.1, -0.2, 32),  # passes: ratio below, logprob above
        _result(1.0, -0.1, 33),  # never reached
        _result(1.0, -0.1, 34),
        _result(1.0, -0.1, 35),
        _result(1.0, -0.1, 36),
    ]
    chosen, tried = _run(results)
    assert tried == [0.0, 0.2], "no try after the one that passed"
    assert chosen["tokens"] == [32], "the passing try, not a better-scoring later one"


def test_a_single_temperature_is_untouched_when_it_passes():
    results = [_result(1.0, -0.1, 41)]
    chosen, tried = _run(results)
    assert tried == [0.0]
    assert chosen["tokens"] == [41]
