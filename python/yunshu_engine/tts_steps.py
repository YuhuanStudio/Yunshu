# Upstream (derived): Blaizzy/mlx-audio (MIT) mlx_audio/tts/models/qwen3_tts/qwen3_tts.py (v0.6.8)
#   Model.generate (VoiceDesign / CustomVoice routing), generate_voice_design, generate_custom_voice,
#   _generate_with_instruct (the non-streaming path)
"""Qwen3-TTS (VoiceDesign / CustomVoice) synthesis as a generator, so the main LLM can decode between its steps.

Upstream's non-streaming ``_generate_with_instruct`` runs the whole talker loop (about 25 ms per codec frame, 1.4-2.2 s
for a sentence or two) and then the one-shot vocoder decode inside one call. Its ``stream=True`` mode yields audio every
few frames but decodes it with the streaming vocoder, which is not sample-identical (max int16 difference 82-170 on
the SPEC-34 sentences). ``qwen3_tts_steps`` runs the same loop, the same sampler draws and the same one-shot decode, and
yields every ``slice_s`` seconds of talker frames; the final decode is its own step. Yielded items are ``None`` (a pause
point) except the last, the ``GenerationResult`` ``generate`` would have yielded.

``supported`` says whether a ``generate`` call qualifies (VoiceDesign or CustomVoice checkpoint, no reference audio, no
streaming); the engine keeps ``model.generate`` for the rest.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from typing import Any

_KWARGS = frozenset(
    {
        "text",
        "voice",
        "instruct",
        "temperature",
        "max_tokens",
        "top_k",
        "top_p",
        "repetition_penalty",
        "lang_code",
        "verbose",
    }
)
_NEEDED = (
    "_prepare_generation_inputs",
    "_sample_token",
    "_resolve_generation_options",
    "talker",
    "speech_tokenizer",
)


def supported(model: Any, gen_kwargs: dict) -> bool:
    """True when ``qwen3_tts_steps`` reproduces ``model.generate(**gen_kwargs)`` exactly."""
    if "qwen3_tts" not in type(model).__module__.lower():
        return False
    if not all(hasattr(model, n) for n in _NEEDED):
        return False
    kind = getattr(getattr(model, "config", None), "tts_model_type", None)
    if kind not in ("voice_design", "custom_voice"):
        return False
    # upstream ``generate`` swallows any other key (``language``, ``seed`` ...) in ``**kwargs`` without using it
    if gen_kwargs.get("ref_audio") is not None or gen_kwargs.get("stream"):
        return False
    if gen_kwargs.get("speed") not in (None, 1.0):
        return False
    if kind == "voice_design" and not gen_kwargs.get("instruct"):
        return False
    if kind == "custom_voice" and not gen_kwargs.get("voice"):
        return False
    return not gen_kwargs.get("verbose")


def qwen3_tts_steps(model, *, slice_s: float, **gen_kwargs) -> Generator[Any]:
    """The ``GenerationResult`` stream of ``model.generate(**gen_kwargs)``, with ``None`` pause points before it."""
    import mlx.core as mx
    from mlx_audio.tts.models.base import GenerationResult
    from mlx_audio.tts.models.qwen3_tts.qwen3_tts import format_duration

    gen_kwargs = {k: v for k, v in gen_kwargs.items() if k in _KWARGS and v is not None}
    kind = model.config.tts_model_type
    text = gen_kwargs["text"]
    language = gen_kwargs.get("lang_code", "auto")
    opts = model._resolve_generation_options(
        gen_kwargs.get("temperature"),
        gen_kwargs.get("max_tokens"),
        gen_kwargs.get("top_k"),
        gen_kwargs.get("top_p"),
        gen_kwargs.get("repetition_penalty"),
    )
    if kind == "voice_design":
        speaker, instruct = None, gen_kwargs["instruct"]
    else:
        speaker, instruct = gen_kwargs["voice"], gen_kwargs.get("instruct")
        if speaker.lower() not in [s.lower() for s in model.supported_speakers]:
            raise ValueError(
                f"Speaker '{speaker}' not supported. Available: {model.supported_speakers}"
            )
        if model.config.tts_model_size == "0b6":
            instruct = None
    if model.speech_tokenizer is None:
        raise ValueError("Speech tokenizer not loaded")

    start_time = time.time()
    input_embeds, trailing_text_hidden, tts_pad_embed = (
        model._prepare_generation_inputs(
            text=text, language=language, speaker=speaker, instruct=instruct
        )
    )
    yield None
    cache = model.talker.make_cache()
    code_cache = model.talker.code_predictor.make_cache()
    generated_codes: list = []
    generated_token_ids: list[int] = []
    config = model.config.talker_config
    eos_token_id = config.codec_eos_token_id
    suppress_tokens = [
        i
        for i in range(config.vocab_size - 1024, config.vocab_size)
        if i != eos_token_id
    ]
    trailing_idx = 0
    last = time.perf_counter()
    for _step in range(opts["max_tokens"]):
        logits, hidden = model.talker(input_embeds, cache=cache)
        next_token = model._sample_token(
            logits,
            temperature=opts["temperature"],
            top_k=opts["top_k"],
            top_p=opts["top_p"],
            repetition_penalty=opts["repetition_penalty"],
            generated_tokens=(generated_token_ids if generated_token_ids else None),
            suppress_tokens=suppress_tokens,
        )
        is_eos = next_token[0, 0] == eos_token_id
        code_tokens = [next_token]
        code_hidden = hidden[:, -1:, :]
        for c in code_cache:
            c.keys = None
            c.values = None
            c.offset = 0
        for code_idx in range(config.num_code_groups - 1):
            if code_idx == 0:
                code_0_embed = model.talker.get_input_embeddings()(next_token)
                code_input = mx.concatenate([code_hidden, code_0_embed], axis=1)
            else:
                code_input = model.talker.code_predictor.codec_embedding[code_idx - 1](
                    code_tokens[-1]
                )
            code_logits, code_cache, _ = model.talker.code_predictor(
                code_input, cache=code_cache, generation_step=code_idx
            )
            code_tokens.append(
                model._sample_token(
                    code_logits,
                    temperature=opts["temperature"],
                    top_k=opts["top_k"],
                    top_p=opts["top_p"],
                )
            )
        all_codes = mx.concatenate(code_tokens, axis=1)
        if trailing_idx < trailing_text_hidden.shape[1]:
            text_embed = trailing_text_hidden[:, trailing_idx : trailing_idx + 1, :]
            trailing_idx += 1
        else:
            text_embed = tts_pad_embed
        codec_embed = model.talker.get_input_embeddings()(next_token)
        for i, code in enumerate(code_tokens[1:]):
            codec_embed = codec_embed + model.talker.code_predictor.codec_embedding[i](
                code
            )
        input_embeds = text_embed + codec_embed
        mx.eval(input_embeds, is_eos)
        if is_eos.item():
            break
        generated_token_ids.append(int(next_token[0, 0]))
        generated_codes.append(all_codes)
        if time.perf_counter() - last >= slice_s:
            yield None
            last = time.perf_counter()

    if not generated_codes:
        mx.clear_cache()
        return
    yield None  # the one-shot vocoder decode is its own step
    codes = mx.stack(generated_codes, axis=1)
    audio, audio_lengths = model.speech_tokenizer.decode(codes)
    audio = audio[0]
    valid_len = int(audio_lengths[0])
    if valid_len > 0 and valid_len < audio.shape[0]:
        audio = audio[:valid_len]
    mx.eval(audio)
    elapsed_time = time.time() - start_time
    samples = audio.shape[0]
    token_count = len(generated_codes)
    duration_seconds = samples / model.sample_rate
    rtf = duration_seconds / elapsed_time if elapsed_time > 0 else 0
    yield GenerationResult(
        audio=audio,
        samples=samples,
        sample_rate=model.sample_rate,
        segment_idx=0,
        token_count=token_count,
        audio_duration=format_duration(duration_seconds),
        real_time_factor=rtf,
        prompt={
            "tokens": token_count,
            "tokens-per-sec": token_count / elapsed_time if elapsed_time > 0 else 0,
        },
        audio_samples={
            "samples": samples,
            "samples-per-sec": samples / elapsed_time if elapsed_time > 0 else 0,
        },
        processing_time_seconds=elapsed_time,
        peak_memory_usage=mx.get_peak_memory() / 1e9,
    )
