# Upstream (derived): Blaizzy/mlx-audio (MIT) mlx_audio/stt/models/qwen3_asr/qwen3_asr.py (v0.6.10)
#   Qwen3ASRModel._generate_one / _generate_single_chunk / stream_generate
"""Qwen3-ASR transcription as a generator, so the main LLM can decode between its steps.

Upstream's ``Qwen3ASRModel.generate`` is one call: the audio encoder, the prompt prefill and every decoded token run
inside it, so the MLX thread is held for the whole transcription (SPEC-28 measured a 332 ms decode stall for a 10 s
clip). ``qwen3_asr_steps`` runs the same computation (same encoder, same ``generate_step``, same sampler, same text
assembly) but yields after the audio encoder, after the input embeddings and every ``slice_s`` seconds of decoded
tokens; ``run_stepped`` turns each advance into one engine task. The result is the ``STTOutput`` ``generate`` returns.

Only the single-chunk-batch form is reproduced (``batch_size`` 1, no streaming, one audio input): ``supported``
says whether a call qualifies, and the engine keeps the plain ``generate`` for the rest.
"""

from __future__ import annotations

import inspect
import logging
import textwrap
import time
from collections.abc import Generator
from typing import Any

from .blocks.owned import unbound_class
from .stt_steps import Family, Pacer, TextPieces

logger = logging.getLogger(__name__)
_ENCODER: dict[str, Any] = {}

_NEEDED = (
    "stream_generate",
    "_preprocess_audio",
    "get_audio_features",
    "_build_inputs_embeds",
    "_build_prompt",
    "_eos_token_ids",
    "extract_language",
    "_language_name",
)

# kwargs ``qwen3_asr_steps`` honours; ``verbose``, ``stream`` and ``batch_size`` > 1 keep the plain ``generate``.
_KWARGS = frozenset(
    {
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "min_tokens_to_keep",
        "repetition_penalty",
        "repetition_context_size",
        "language",
        "prefill_step_size",
        "chunk_duration",
        "min_chunk_duration",
        "system_prompt",
        "hotwords",
    }
)


def _encoder_steps_fn():
    """``AudioEncoder.__call__`` with an evaluation (and a yield when a slice is due) after the conv stage and every layer.

    The installed source is rewritten with three exact substitutions (SPEC-36, same technique as ``whisper_steps``); a miss
    leaves the plain ``get_audio_features`` call, which is one task of 350 ms for a five minute clip."""
    if "fn" in _ENCODER:
        return _ENCODER["fn"]
    fn = None
    try:
        from mlx_audio.stt.models.qwen3_asr import qwen3_asr as up

        src = textwrap.dedent(inspect.getsource(up.AudioEncoder.__call__))
        for old, new in (
            (
                "def __call__(\n    self,\n    input_features",
                "def call_steps(\n    self,\n    pacer,\n    input_features",
            ),
            (
                "    x = x + pos_emb[None, :, :]\n",
                "    x = x + pos_emb[None, :, :]\n    mx.eval(x)\n    if pacer.due():\n        yield\n        pacer.reset()\n",
            ),
            (
                "        hidden_states = layer(hidden_states, mask=attention_mask)\n",
                "        hidden_states = layer(hidden_states, mask=attention_mask)\n"
                "        mx.eval(hidden_states)\n        if pacer.due():\n            yield\n            pacer.reset()\n",
            ),
        ):
            if src.count(old) != 1:
                raise RuntimeError(f"qwen3_asr source changed: {old.strip()[:60]!r}")
            src = src.replace(old, new)
        ns = dict(vars(up))
        exec(compile(src, "<yunshu stepped qwen3 audio encoder>", "exec"), ns)  # noqa: S102
        fn = ns["call_steps"]
    except Exception as e:
        logger.warning("qwen3-asr stepped audio encoder off: %s", e)
    _ENCODER["fn"] = fn
    return fn


def inner(model: Any) -> Any:
    """The ``Qwen3ASRModel`` behind mlx-audio's ``Model`` wrapper (which forwards attributes to it)."""
    return getattr(model, "_model", model)


def step_kwargs(kwargs: dict) -> dict:
    """The kwargs ``qwen3_asr_steps`` takes; upstream ``generate`` drops every other one (``**kwargs`` then ``del``)."""
    return {k: v for k, v in kwargs.items() if k in _KWARGS}


def supported(model: Any, audio: Any, kwargs: dict) -> bool:
    """True when ``qwen3_asr_steps`` reproduces ``model.generate(audio, **kwargs)`` exactly."""
    model = inner(model)
    if unbound_class(type(model)).__name__ != "Qwen3ASRModel" or not all(
        hasattr(model, n) for n in _NEEDED
    ):
        return False
    if not hasattr(model, "_tokenizer") or not hasattr(model, "_feature_extractor"):
        return False
    if not isinstance(audio, str):
        return False
    if kwargs.get("batch_size") not in (None, 1) or kwargs.get("stream"):
        return False
    if kwargs.get("verbose"):
        return False
    return not isinstance(kwargs.get("language"), list)


def _stream_steps(
    model,
    audio,
    *,
    max_tokens,
    sampler,
    logits_processors,
    language,
    prefill_step_size,
    system_prompt,
    slice_s,
    out: list,
) -> Generator[Any]:
    """``stream_generate`` of one chunk, yielding after the encoder, the embeddings and each ``slice_s`` of tokens.
    Appends ``(token_ids, prompt_tokens)`` to ``out``."""
    import mlx.core as mx
    from mlx_audio.lm.generate import generate_step

    input_features, feature_attention_mask, num_audio_tokens = model._preprocess_audio(
        audio
    )
    input_ids = model._build_prompt(num_audio_tokens, language, system_prompt)
    eos = model._eos_token_ids()
    pacer = Pacer(slice_s)
    steps = _encoder_steps_fn()
    if (
        steps is not None
        and unbound_class(type(model.audio_tower)).__name__ == "AudioEncoder"
    ):
        audio_features = yield from steps(
            model.audio_tower, pacer, input_features, feature_attention_mask
        )
    else:
        audio_features = model.get_audio_features(
            input_features, feature_attention_mask
        )
    mx.eval(audio_features)
    del input_features, feature_attention_mask
    mx.clear_cache()
    yield
    inputs_embeds = model._build_inputs_embeds(input_ids, audio_features)
    mx.eval(inputs_embeds)
    del audio_features
    mx.clear_cache()
    input_embeddings = inputs_embeds[0]
    prompt = input_ids[0] if input_ids.ndim > 1 else input_ids
    del inputs_embeds
    mx.clear_cache()
    yield
    tokens: list[int] = []
    pieces = TextPieces(lambda t: model._tokenizer.decode(t, skip_special_tokens=True))
    # without a language the reply opens with "language X<asr_text>": nothing is given out before that is past
    held = "" if language is None else None
    pacer.reset()
    for token, _ in generate_step(
        prompt=prompt,
        input_embeddings=input_embeddings,
        model=model,
        max_tokens=max_tokens,
        sampler=sampler,
        logits_processors=logits_processors,
        prefill_step_size=prefill_step_size,
        prompt_progress_callback=None,
    ):
        if int(token) in eos:
            break
        tokens.append(int(token))
        piece = pieces.new(tokens)
        if held is not None:
            held += piece
            piece = ""
            if "<asr_text>" in held:
                piece, held = held.split("<asr_text>", 1)[1], None
            elif len(held) > 64:  # no tag at all
                piece, held = held, None
        if piece:
            yield piece
        if pacer.due():
            yield
            pacer.reset()
    if held:  # a short reply without a tag
        yield held
    out.append((tokens, int(input_ids.shape[1])))


def qwen3_asr_steps(
    model,
    audio: str,
    *,
    slice_s: float,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    repetition_penalty: float | None = None,
    repetition_context_size: int = 100,
    language: str | None = None,
    prefill_step_size: int = 2048,
    chunk_duration: float = 1200.0,
    min_chunk_duration: float = 1.0,
    system_prompt: str | None = None,
    hotwords: list[str] | None = None,
) -> Generator[Any, None, Any]:
    """``model.generate(audio, ...)`` of ``Qwen3ASRModel`` as a generator (returns the ``STTOutput``)."""
    import mlx.core as mx
    import numpy as np
    from mlx_audio.lm.sample_utils import make_logits_processors, make_sampler
    from mlx_audio.stt.models.base import STTOutput
    from mlx_audio.stt.models.qwen3_asr import qwen3_asr as up
    from mlx_audio.stt.utils import load_audio, merge_hotwords

    model = inner(model)
    system_prompt = merge_hotwords(system_prompt, hotwords)
    language = model._language_name(language)
    start_time = time.time()
    wav = load_audio(audio)
    audio_np = np.array(wav) if isinstance(wav, mx.array) else wav
    total_duration = up._audio_duration(audio_np, model.sample_rate)
    chunks = up.split_audio_into_chunks(
        audio_np,
        sr=model.sample_rate,
        chunk_duration=chunk_duration,
        min_chunk_duration=min_chunk_duration,
    )
    chunk_end_times = [offset for _, offset in chunks[1:]] + [total_duration]
    sampler = make_sampler(
        temperature, top_p, min_p, min_tokens_to_keep=min_tokens_to_keep, top_k=top_k
    )
    logits_processors = (
        make_logits_processors(
            repetition_penalty=repetition_penalty,
            repetition_context_size=repetition_context_size,
        )
        if repetition_penalty
        else None
    )
    all_texts: list[str] = []
    segments: list[dict] = []
    total_prompt = total_gen = 0
    yield  # the audio is decoded; the first device work is its own task
    for (chunk_audio, offset_sec), chunk_end in zip(
        chunks, chunk_end_times, strict=True
    ):
        out: list = []
        if max_tokens > 0:
            yield from _stream_steps(
                model,
                chunk_audio,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                language=language,
                prefill_step_size=prefill_step_size,
                system_prompt=system_prompt,
                slice_s=slice_s,
                out=out,
            )
            tokens, prompt_tokens = out[0]
        else:
            tokens, prompt_tokens = [], 0
        text = model._tokenizer.decode(tokens, skip_special_tokens=True)
        chunk_language = language
        if language is None:
            chunk_language, text = model.extract_language(text)
        all_texts.append(text)
        total_prompt += prompt_tokens
        total_gen += len(tokens)
        segments.append(
            {
                "text": text,
                "language": chunk_language,
                "start": offset_sec,
                "end": chunk_end,
            }
        )
        mx.clear_cache()
        yield
    end_time = time.time()
    full_text = up._join_chunk_texts(all_texts, [s["language"] for s in segments])
    elapsed = end_time - start_time
    return STTOutput(
        text=full_text,
        segments=segments,
        language=[s["language"] for s in segments],
        prompt_tokens=total_prompt,
        generation_tokens=total_gen,
        total_tokens=total_prompt + total_gen,
        total_time=elapsed,
        prompt_tps=total_prompt / elapsed if end_time > start_time else 0,
        generation_tps=total_gen / elapsed if end_time > start_time else 0,
    )


def _matches(model: Any) -> bool:
    return unbound_class(type(inner(model))).__name__ == "Qwen3ASRModel"


def _steps(model: Any, audio: Any, slice_s: float, kwargs: dict):
    return qwen3_asr_steps(inner(model), audio, slice_s=slice_s, **step_kwargs(kwargs))


FAMILY = Family("qwen3_asr", _matches, supported, _steps)
