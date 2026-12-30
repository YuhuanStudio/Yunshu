"""Measured transient working sets of the non-LLM engines (what a request needs beyond the resident weights).

Every table is a set of measured points: ``(size of the request, peak - active-before in GiB)`` taken by
scripts/research/modality_working_set.py through gpuq on the M5 (results: results/modv2-b43/ws_*.jsonl of 2026-11-25,
the job named beside each table). The estimate of a request is the measured value of the smallest measured size that
is at least as large (never an interpolation: between two points it is the larger one). Above the largest measured
size it is the largest measured value, which is only honest where the measurement had levelled off; a table whose
last points still grew says so. Here a request whose model family has no measurement gets no estimate (0): it is
counted as GPU-busy but reserves nothing (reported, never invented). Native mflux picture families instead keep
bounded measurements in ``arch.formats.picture_families`` and refuse unmeasured sizes before execution.

Measured on one checkpoint per family (the figure is the model's activations, so another size of the same family is
off by its width): Z-Image-Turbo-MLX-4bit, Kokoro-82M-bf16, Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16, Qwen3-ASR-1.7B-bf16,
whisper-small-mlx, Qwen3-VL-Embedding-2B-4bit, Qwen3-Reranker-0.6B; cohere-transcribe-2.0 and -nano (SPEC-36; whisper-large-v3 measured 0.87-0.93 GiB, the same as small).
"""

from __future__ import annotations

from typing import Any

GIB = 1 << 30

Points = tuple[tuple[float, float], ...]

# image: key = width * height (pixels). VAE decode of one piece up to 1 megapixel (the cliff: 1024^2 13.3 GiB), in
# parts above 1 MP (the engine's own rule, ``width * height > 1024 * 1024``) at a flat ~5.06 GiB, measured at 1280^2 /
# 1536^2 / 2048^2 and again for the decode in parts at 2048^2 (VAE alone, peak 5.16 with 0.15 of weights, 12-26).
IMAGE_UNTILED: Points = ((512 * 512, 5.055), (768 * 768, 7.479), (1024 * 1024, 13.298))
# flat from 1280^2 to 2048^2 (b43-ws2-image)
IMAGE_TILED: Points = ((2048 * 2048, 5.059),)
IMAGE_TILE_ABOVE_PIXELS = 1024 * 1024

# tts: key = characters of the text. Kokoro levels off at 2.8 GiB from 720 characters on (it splits long text);
# the Qwen3-TTS curve is the running maximum of the measurement (360 chars 6.05, 720 chars 4.97: the figure follows the
# generated audio length) and is still growing at its last point (2880 chars 13.4 GiB): above that it is a floor.
TTS: dict[str, Points] = {
    "kokoro": (
        (45, 0.839),
        (90, 1.614),
        (180, 2.282),
        (360, 2.472),
        (720, 2.791),
        (2880, 2.796),
    ),
    "qwen3_tts": (
        (45, 1.901),
        (90, 3.465),
        (180, 4.927),
        (360, 6.048),
        (720, 6.048),
        (2880, 13.358),
    ),
}

# asr: key = seconds of audio. Whisper works in 30 s windows (flat); Qwen3-ASR grows with the audio and was still
# growing at 300 s (3.0 GiB): above that the figure is a floor.
ASR: dict[str, Points] = {
    "whisper": ((5, 0.885), (30, 0.9), (120, 0.938), (300, 0.998)),
    "qwen3_asr": ((5, 0.95), (30, 1.315), (120, 2.016), (300, 3.043), (331, 3.323)),
    # Cohere Transcribe 2 and its Nano (cohere_asr_v2): 35 s windows, so the figure flattens (SPEC-36: 7 / 50 / 331 s clips,
    # the larger of the two checkpoints, unsliced)
    "cohere_asr_v2": ((8, 0.035), (50, 0.162), (331, 0.236)),
}

# embedding (VL embedding engine): key = words of text over every item of the call (text-only inputs measured).
EMBED: Points = ((16, 0.227), (512, 0.773), (8192, 0.885))

# rerank / score (one forward per pair): key = words of the longest query + document pair.
RERANK: Points = ((34, 0.125), (130, 0.288), (514, 0.685))


# sentence encoder (one forward per text): key = characters of the longest text (never fewer than its tokens; the
# engine cuts at 512 tokens). Measured with random weights in the shapes of MiniLM-L6 / bge-base (hidden up to 768) and
# of bge-large (scripts/research/encoder_workspace.py, job 1223-122347).
ENCODER: Points = ((32, 0.013), (128, 0.054), (512, 0.218))
ENCODER_LARGE: Points = ((32, 0.029), (128, 0.133), (512, 0.541))


def encoder_bytes(hidden_size: int, texts: Any) -> int:
    longest = max((len(t) for t in texts if isinstance(t, str)), default=0)
    if not longest:
        return 0
    return step_up(ENCODER_LARGE if hidden_size > 768 else ENCODER, longest)


def step_up(points: Points, size: float) -> int:
    """Bytes of the measured point with the smallest size >= ``size`` (the largest point above the range)."""
    for key, gib in points:
        if size <= key:
            return int(gib * GIB)
    return int(points[-1][1] * GIB)


def image_bytes(width: int, height: int) -> int:
    pixels = max(1, int(width)) * max(1, int(height))
    if pixels > IMAGE_TILE_ABOVE_PIXELS:
        return step_up(IMAGE_TILED, pixels)
    return step_up(IMAGE_UNTILED, pixels)


def family_of(model: Any, families: dict[str, Points]) -> str | None:
    """The measured family the loaded model belongs to, by the module path of its class (``mlx_audio.tts.models.kokoro``)."""
    module = type(model).__module__.lower() if model is not None else ""
    for name in families:
        if name in module:
            return name
    return None


def words(value: Any) -> int:
    return len(value.split()) if isinstance(value, str) else 0
