# Upstream (derived): Blaizzy/mlx-audio (MIT) mlx_audio/stt/models/whisper/whisper.py (v0.6.10)
#   Model.generate, DecodingTask.run, DecodingTask._main_loop, DecodingTask._get_audio_features, AudioEncoder.__call__
"""Whisper transcription as a generator, so the main LLM can decode between its steps.

Upstream's ``Whisper.generate`` is one call: the log-mel of the whole clip, then for every 30 s window the encoder, the
language detection and the whole decode loop (with temperature fallback retries) run inside it. This module does not copy
those ~500 lines. It rewrites the *installed* source with a handful of exact textual substitutions (each must match
exactly once, or the family reports itself unsupported and the plain ``generate`` call stays) so that:

- ``generate`` becomes a generator that yields after the audio is decoded, after the mel, around the word-timestamp pass
  and between windows (``decode_with_fallback`` is a sub-generator, so a fallback retry is steps too);
- ``DecodingTask.run`` yields after the encoder (iterated block by block, ``AudioEncoder.__call__`` written out here) and
  ``_main_loop`` yields every ``slice_s`` of decoded tokens.

Nothing else changes: the same options, the same logit filters, the same temperature schedule, the same segment
assembly, so the transcript is the one ``generate`` returns (checked against a deterministic decode, ``temperature=0.0``).
Randomness: only ``temperature > 0`` draws from the global ``mx.random`` stream (``categorical``); the default served
schedule ``(0.0, 0.2, ..., 1.0)`` falls back to sampling on a compression-ratio or log-probability failure, which is why a
call with fallback is not repeatable even unsliced.
"""

from __future__ import annotations

import inspect
import logging
import textwrap
from collections.abc import Generator
from typing import Any

from .stt_steps import Family, Pacer

logger = logging.getLogger(__name__)

_BUILT: dict[str, Any] = {}


def _sub(src: str, pairs: tuple[tuple[str, str], ...]) -> str:
    for old, new in pairs:
        if src.count(old) != 1:
            raise RuntimeError(f"whisper source changed: {old.strip()[:70]!r}")
        src = src.replace(old, new)
    return src


def encoder_steps(encoder, x, pacer: Pacer) -> Generator[None, None, Any]:
    """``AudioEncoder.__call__`` with an evaluation (and a yield when a slice is due) after each block."""
    import mlx.core as mx
    import mlx.nn as nn

    x = nn.gelu(encoder.conv1(x))
    x = nn.gelu(encoder.conv2(x))
    assert x.shape[1:] == encoder._positional_embedding.shape, "incorrect audio shape"
    x = x + encoder._positional_embedding
    for block in encoder.blocks:
        x, _, _ = block(x)
        mx.eval(x)
        if pacer.due():
            yield
            pacer.reset()
    return encoder.ln_post(x)


def _prepare_steps(model, audio) -> Generator[None, None, Any]:
    """``_prepare_audio``: decode the file, yield, build the mel of the whole clip, yield."""
    import mlx.core as mx
    from mlx_audio.stt.utils import load_audio

    if isinstance(audio, str):
        audio = load_audio(audio)
    yield
    mel, frames = model._prepare_audio(audio)
    mx.eval(mel)
    yield
    return mel, frames


def _detect_language_steps(
    model, mel, language, pacer: Pacer
) -> Generator[None, None, Any]:
    """``_detect_language``: the same encoder pass and one-token decoder step, the encoder sliced."""
    if language is not None:
        return language
    if not model.is_multilingual:
        return "en"
    from mlx_audio.stt.models.whisper.audio import N_FRAMES, pad_or_trim

    seg = pad_or_trim(mel, N_FRAMES, axis=-2).astype(model.dtype)
    pacer.reset()
    feats = yield from encoder_steps(model.encoder, seg[None], pacer)
    _, probs = model.detect_language(feats[0])
    return max(probs, key=probs.get)


def _decode_steps(model, segment, options, pacer: Pacer) -> Generator[None, None, Any]:
    """``model.decode(segment, options)`` of one window: ``DecodingTask(...).run`` as a sub-generator."""
    task = _build()["task"](model, options)
    task._pacer = pacer
    pacer.reset()
    result = yield from task.run_steps(segment[None])
    return result[0]


def _build() -> dict[str, Any]:
    """Compile the stepped ``generate`` / ``DecodingTask`` from the installed upstream source (once)."""
    if _BUILT:
        return _BUILT
    from mlx_audio.stt.models.whisper import decoding as dec
    from mlx_audio.stt.models.whisper import whisper as wh

    def fn(cls, name: str, pairs, new_name: str, ns: dict):
        src = textwrap.dedent(inspect.getsource(getattr(cls, name)))
        src = _sub(src, ((f"def {name}(", f"def {new_name}("),) + pairs)
        exec(compile(src, f"<yunshu stepped {name}>", "exec"), ns)  # noqa: S102
        return ns[new_name]

    dns = dict(vars(dec))
    dns["_encoder_steps"] = encoder_steps
    run_steps = fn(
        dec.DecodingTask,
        "run",
        (
            (
                "audio_features: mx.array = self._get_audio_features(mel)  # encoder forward pass",
                "audio_features: mx.array = yield from self._get_audio_features_steps(mel)",
            ),
            (
                "tokens, sum_logprobs, no_speech_probs = self._main_loop(audio_features, tokens)",
                "tokens, sum_logprobs, no_speech_probs = yield from self._main_loop_steps(audio_features, tokens)",
            ),
        ),
        "run_steps",
        dns,
    )
    main_loop = fn(
        dec.DecodingTask,
        "_main_loop",
        (
            (
                "        sum_logprobs = next_sum_logprobs\n\n    return",
                "        sum_logprobs = next_sum_logprobs\n"
                "        if self._pacer.due():\n"
                "            yield\n"
                "            self._pacer.reset()\n\n    return",
            ),
        ),
        "_main_loop_steps",
        dns,
    )
    features = fn(
        dec.DecodingTask,
        "_get_audio_features",
        (
            (
                "audio_features = self.model.encoder(mel)",
                "audio_features = yield from _encoder_steps(self.model.encoder, mel, self._pacer)",
            ),
        ),
        "_get_audio_features_steps",
        dns,
    )
    task = type(
        "SteppedDecodingTask",
        (dec.DecodingTask,),
        {
            "run_steps": run_steps,
            "_main_loop_steps": main_loop,
            "_get_audio_features_steps": features,
        },
    )
    gns = dict(vars(wh))
    gns.update(
        _prepare_steps=_prepare_steps,
        _detect_language_steps=_detect_language_steps,
        _decode_steps=_decode_steps,
    )
    generate = fn(
        wh.Model,
        "generate",
        (
            (
                "def generate_steps(\n    self,\n    audio:",
                "def generate_steps(\n    self,\n    pacer,\n    audio:",
            ),
            (
                "mel, content_frames = self._prepare_audio(audio)",
                "mel, content_frames = yield from _prepare_steps(self, audio)",
            ),
            (
                "language = self._detect_language(mel, language=language)",
                "language = yield from _detect_language_steps(self, mel, language, pacer)",
            ),
            (
                "decode_result = self.decode(segment, options)",
                "decode_result = yield from _decode_steps(self, segment, options, pacer)",
            ),
            (
                "result: DecodingResult = decode_with_fallback(mel_segment)",
                "result: DecodingResult = yield from decode_with_fallback(mel_segment)",
            ),
            (
                "                    add_word_timestamps(\n",
                "                    yield\n                    add_word_timestamps(\n",
            ),
        ),
        "generate_steps",
        gns,
    )
    _BUILT.update(task=task, generate=generate)
    return _BUILT


def available() -> bool:
    """True when the installed whisper source still takes the rewrites (else every call keeps ``generate``)."""
    try:
        _build()
        return True
    except Exception as e:
        logger.warning("whisper stepped path off: %s", e)
        return False


def _matches(model: Any) -> bool:
    cls = type(model)
    return cls.__name__ == "Model" and cls.__module__.endswith("whisper.whisper")


def supported(model: Any, audio: Any, kwargs: dict) -> bool:
    if not isinstance(audio, str) or kwargs.get("stream") or kwargs.get("verbose"):
        return False
    return available()


def whisper_steps(
    model: Any, audio: str, slice_s: float, **kwargs
) -> Generator[None, None, Any]:
    """``model.generate(audio, **kwargs)`` as a generator (returns the ``STTOutput``)."""
    pacer = Pacer(slice_s)
    result = yield from _build()["generate"](model, pacer, audio, **kwargs)
    return result


def _steps(model: Any, audio: Any, slice_s: float, kwargs: dict):
    return whisper_steps(model, audio, slice_s, **kwargs)


FAMILY = Family("whisper", _matches, supported, _steps)
