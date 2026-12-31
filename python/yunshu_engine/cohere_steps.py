# Upstream (derived): Blaizzy/mlx-audio (MIT) mlx_audio/stt/models/cohere_asr_v2/cohere_asr_v2.py (v0.6.10)
#   Model.generate, Encoder.__call__
# Upstream (inspired): ninehills/cohere-asr-mlx (MIT) at 0fabd5f, src/cohere_asr_opt/mlx_model.py: the next decoder step
#   is submitted before the last token is read, and the encoder evaluated once where that fits a slice (B-567);
#   no code is copied
"""Cohere Transcribe 2 / Transcribe 2 Nano (``cohere_asr_v2``) as a generator, so the main LLM can decode between steps.

Upstream's ``Model`` already exposes ``encode`` / ``decode`` / ``make_cache`` / ``prompt_tokens`` and a frontend; only its
``generate`` loop (35 s windows split at the quietest point, greedy decode, optional word alignment) is one call. This
generator is that loop with a yield after the features, after every encoder layer that exhausts a slice, every ``slice_s`` of
decoded tokens, and before the word-alignment pass. The result is the ``STTOutput`` upstream returns, plus the detected
language (upstream returns the requested one; with ``auto`` it returns the string ``auto``, which is no answer).

Language: ``language=None`` / ``"auto"`` decodes with the ``<|unklang|>`` prompt (the model identifies the language itself and
never prints a label). The label for the response is the highest-scoring language token at the language slot of the same
prompt (one decoder prefill of the first window, ``detect_language``), reported only when its probability among the 14
supported languages clears ``_LID_MIN_PROB``; otherwise the field stays empty and the engine answers ``und``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

from .stt_segment import cuts
from .stt_steps import Family, Pacer, TextPieces

logger = logging.getLogger(__name__)

_WINDOW_S, _TARGET_S = 35.0, 26.0  # upstream's window; cuts aim below it
_BATCH = 8  # windows decoded side by side

LANGUAGES = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)
_LID_MIN_PROB = 0.5


def normalize_language(language: Any) -> str:
    """The code upstream takes: ``auto`` for none, ``zh-CN`` / ``zh_TW`` -> ``zh``; anything else is the caller's error."""
    if language is None or str(language).strip().lower() in ("", "auto", "und"):
        return "auto"
    code = str(language).strip().lower().replace("_", "-").split("-")[0]
    if code not in LANGUAGES:
        raise ValueError(
            f"language: {language!r} is not supported by this model (supported: {', '.join(LANGUAGES)}, or auto)"
        )
    return code


def _matches(model: Any) -> bool:
    return type(model).__module__.endswith("cohere_asr_v2.cohere_asr_v2")


def supported(model: Any, audio: Any, kwargs: dict) -> bool:
    return (
        isinstance(audio, (str, Path))
        and not kwargs.get("stream")
        and not kwargs.get("verbose")
    )


def detect_language(model, memory, valid, transcript_mode: str):
    """``(code, probability)`` of the best language token at the language slot of the prompt for this window."""
    import mlx.core as mx

    prompt = model.prompt_tokens("auto", transcript_mode)[
        :-1
    ]  # up to the slot the language token fills
    ids = []
    for code in LANGUAGES:
        tid = model._tokenizer.token_to_id(f"<|{code}|>")
        if tid is None:
            return None, 0.0
        ids.append(tid)
    logits = model.decode(mx.array([prompt]), memory, valid, model.make_cache())[0, -1]
    probs = mx.softmax(logits[mx.array(ids)].astype(mx.float32), axis=-1)
    best = int(mx.argmax(probs).item())  # type: ignore[arg-type]
    return LANGUAGES[best], float(probs[best].item())  # type: ignore[arg-type]


def _encode(
    model, features, lengths, capture, pacer: Pacer
) -> Generator[None, None, Any]:
    """``Encoder.__call__`` and the decoder's projection: ``(memory, valid, captured states)``.

    Evaluated once for the whole window when the measured time of that fits in a slice (every evaluation in between is a
    wait for the GPU); otherwise, and until it has been measured, layer by layer with a pause when a slice is due. The
    rate is this model's on this machine, so a slower one keeps the split by itself."""
    import mlx.core as mx

    encoder = model.model["encoder"]
    rates = model.__dict__.setdefault("_encoder_seconds_per_frame", [])
    frames = features.shape[1]
    whole = bool(rates) and min(rates) * frames <= pacer.slice_s
    spent, since = 0.0, time.perf_counter()
    x, enc_lengths = encoder.subsampler(features, lengths)
    valid = mx.arange(x.shape[1])[None, :] < enc_lengths[:, None]
    states = {}
    for i, layer in enumerate(encoder.layers):
        x = layer(x, valid)
        if i in capture:
            states[i] = x
        if not whole:
            mx.eval(x)
            if pacer.due():
                spent += time.perf_counter() - since
                yield
                pacer.reset()
                since = time.perf_counter()
    memory = model.model["decoder"].proj(encoder.out_norm(x))
    mx.eval(memory, *states.values())
    spent += time.perf_counter() - since
    rates.append(spent / frames)
    del rates[:-8]
    return memory, valid, states


def _greedy(model, ids, memory, valid, cache, budget: int) -> Generator[list[int]]:
    """The greedy tokens of a batch of windows, one list per step, at most ``budget`` steps."""
    import mlx.core as mx

    def step(ids):
        token = mx.argmax(model.decode(ids, memory, valid, cache)[:, -1], axis=-1)
        mx.async_eval(token)
        return token

    token = step(ids)
    for n in range(budget):
        following = step(token[:, None]) if n + 1 < budget else None
        yield token.tolist()  # type: ignore[misc]
        if following is None:
            return
        token = following


def _side_by_side(memories: list, valids: list) -> tuple[Any, Any]:
    """Encoded windows of different lengths as one batch: the shorter ones padded, the padding masked."""
    import mlx.core as mx

    if len(memories) == 1:
        return memories[0], valids[0]
    longest = max(m.shape[1] for m in memories)

    def pad(x):
        short = longest - x.shape[1]
        return mx.pad(x, [(0, 0), (0, short)] + [(0, 0)] * (x.ndim - 2))

    return (
        mx.concatenate([pad(m) for m in memories]),
        mx.concatenate([pad(v) for v in valids]),
    )


def cohere_v2_steps(
    model,
    audio,
    *,
    slice_s: float,
    language=None,
    transcript_mode: str = "verbatim",
    max_tokens: int = 1024,
    word_timestamps: bool = False,
    **_ignored,
) -> Generator[Any, None, Any]:
    """``model.generate(audio, language=..., ...)`` of ``cohere_asr_v2`` as a generator (returns the ``STTOutput``)."""
    import mlx.core as mx
    import numpy as np
    from mlx_audio.stt.models.base import STTOutput
    from mlx_audio.stt.models.cohere_asr_v2.alignment import (
        WordAligner,
        _is_chinese_or_japanese_script,
    )
    from mlx_audio.stt.utils import load_audio

    language = normalize_language(language)
    if word_timestamps and (
        model.config.word_timestamp_layer is None
        or model.config.word_boundary_layer is None
    ):
        raise ValueError("This checkpoint does not contain word timestamp heads")
    pacer = Pacer(slice_s)
    started = time.perf_counter()
    waveform = load_audio(str(audio), sr=model.sample_rate)
    if waveform.size == 0:
        return STTOutput(text="", segments=[], language=None)
    prompt = model.prompt_tokens(language, transcript_mode)
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    budget = min(
        max_tokens,
        model.config.decoder_config.get("max_position_embeddings", 4096) - len(prompt),
    )
    encoder = model.model["encoder"]
    segments: list[dict] = []
    generated = 0
    detected = None
    capture = (
        (model.config.word_timestamp_layer, model.config.word_boundary_layer)
        if word_timestamps
        else ()
    )
    # a long recording is cut at its pauses and its windows are decoded side by side
    bounds = cuts(np.array(waveform), model.sample_rate, _WINDOW_S, target_s=_TARGET_S)
    yield  # the audio is decoded and cut; the first device work is its own task
    pacer.reset()
    for first in range(0, len(bounds), _BATCH):
        windows = []  # (start, end, features, lengths, states)
        memories, valids = [], []
        for start, end in bounds[first : first + _BATCH]:
            features, lengths = model._frontend([waveform[start:end]])
            dtype = encoder.subsampler.layers[0].weight.dtype
            features = features.astype(dtype)
            mx.eval(features, lengths)
            yield
            pacer.reset()
            memory, valid, states = yield from _encode(
                model, features, lengths, capture, pacer
            )
            memories.append(memory)
            valids.append(valid)
            windows.append((start, end, features, lengths, states))
            yield
            pacer.reset()
        memory, valid = _side_by_side(memories, valids)
        if language == "auto" and detected is None:
            code, prob = detect_language(model, memory[:1], valid[:1], transcript_mode)
            if code is not None and prob >= _LID_MIN_PROB:
                detected = code
        rows = len(windows)
        cache, ids = model.make_cache(), mx.array([prompt] * rows)
        tokens: list[list[int]] = [[] for _ in range(rows)]
        done = [False] * rows
        said = [""] * rows  # text of each row not yet given out
        readers = [
            TextPieces(lambda t: model._tokenizer.decode(t, skip_special_tokens=True))
            for _ in range(rows)
        ]
        head, opened = 0, False  # rows speak in their order
        # The next step is submitted before this token is read, so the GPU never waits for the loop. A step submitted
        # behind the end-of-text token is thrown away with its cache.
        for step in _greedy(model, ids, memory, valid, cache, budget):
            for row, token in enumerate(step):
                if done[row]:
                    continue
                if token == model.config.eos_token_id:
                    done[row] = True
                    continue
                tokens[row].append(token)
                said[row] += readers[row].new(tokens[row])
            while head < rows:
                if said[head]:
                    before = (
                        model._tokenizer.decode(
                            tokens[head - 1], skip_special_tokens=True
                        )
                        if head
                        else segments[-1]["text"]
                        if segments
                        else ""
                    )
                    gap = (
                        not opened
                        and before.strip()
                        and not _is_chinese_or_japanese_script(before)
                    )
                    yield (" " if gap else "") + said[head]
                    said[head], opened = "", True
                if not done[head]:
                    break
                head, opened = head + 1, False
            if all(done):
                break
            if pacer.due():
                yield
                pacer.reset()
        for row, (start, end, features, lengths, states) in enumerate(windows):
            # a row cut off by the budget never finished: give out what it still holds
            if row >= head and said[row]:
                yield said[row]
            text = model._tokenizer.decode(
                tokens[row], skip_special_tokens=True
            ).strip()
            segment = {
                "start": start / model.sample_rate,
                "end": end / model.sample_rate,
                "text": text,
            }
            if word_timestamps:
                yield  # the alignment pass is its own task
                c = model.config
                aligner = WordAligner(
                    model._tokenizer,
                    subsampling_factor=c.encoder_config["subsampling_factor"],
                    # a conversion that ships its own alignment tokenizer has its timestamp head sized for it
                    alignment_tokenizer=getattr(model, "_alignment_tokenizer", None),
                )
                length = int(lengths[0].item())
                ctc = model.word_timestamp_head[c.word_timestamp_layer](
                    states[c.word_timestamp_layer].astype(mx.float32)
                )
                boundary = model.word_boundary_head(
                    states[c.word_boundary_layer][:, : (length + 7) // 8].astype(
                        mx.float32
                    ),
                    features[:, :length].astype(mx.float32),
                )
                alignment_language = language
                if language in (None, "auto") and _is_chinese_or_japanese_script(text):
                    alignment_language = "zh"
                segment["words"] = aligner.align(
                    text,
                    alignment_language,
                    np.array(ctc[0]),
                    np.array(boundary[0]),
                    length,
                    start / model.sample_rate,
                )
            segments.append(segment)
            generated += len(tokens[row])
        yield
        pacer.reset()
    no_space = language in ("ja", "zh") or (
        language == "auto"
        and _is_chinese_or_japanese_script("".join(s["text"] for s in segments))
    )
    separator = "" if no_space else " "
    elapsed = time.perf_counter() - started
    count = len(prompt) * len(segments)
    resolved = detected or (None if language == "auto" else language)
    return STTOutput(
        text=separator.join(s["text"] for s in segments),
        segments=segments,
        language=resolved,
        prompt_tokens=count,
        generation_tokens=generated,
        total_tokens=count + generated,
        total_time=elapsed,
    )


def _steps(model: Any, audio: Any, slice_s: float, kwargs: dict):
    return cohere_v2_steps(model, audio, slice_s=slice_s, **kwargs)


def _card(config: dict) -> dict:
    return {
        "languages": list(LANGUAGES),
        "language_detection": True,
        "word_timestamps": "alignment_head_config" in config,
    }


FAMILY = Family(
    "cohere_asr_v2",
    _matches,
    supported,
    _steps,
    always=True,
    model_types=("cohere_asr_v2",),
    card=_card,
)
