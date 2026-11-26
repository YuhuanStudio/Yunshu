"""``modality``: the non-chat engines (embeddings, rerank, speech in/out, OCR) checked on their own wire evidence.

Each mode needs a model of that kind served (the cell ``requires`` the matching trait). Evidence is independent of
the engine's own scoring: embeddings are compared against each other (a paraphrase is nearer than an unrelated text,
a batch equals single requests, ``dimensions`` truncates a prefix), rerank must put the relevant document first, TTS
must return a real PCM WAV whose length grows with the text, ASR must recover the words of audio synthesised by the
operating system's own voice (``say``; a missing ``say`` is INFRA, never a pass), and OCR must read text drawn by
PIL. Image generation (``image``) must return a PNG of the requested size that is not blank, reproducible per seed,
steered by its prompt (``contrast``), and refuse a bogus response_format; ``roundtrip`` runs TTS into ASR (or a VoiceDesign
pair, ``check = "voice_pair"``) and judges the words that come back or the audio that differs.

    [cell.embeddings_geometry]
    kind = "modality"
    mode = "embeddings"
"""

from __future__ import annotations

from ..spec import Cell
from . import Ctx, Outcome, register
from . import modality_embed as embed
from . import modality_idle as idle
from . import modality_speech as speech
from . import modality_vision as vision
from .modality_common import MODES


def validate(cell: Cell) -> None:
    mode = cell.params.get("mode")
    if mode not in MODES:
        raise ValueError(f"modality mode must be one of {MODES}")
    if mode == "image":
        size = str(cell.params.get("size", "512x512")).lower().split("x")
        if len(size) != 2 or not all(s.isdigit() and int(s) >= 64 for s in size):
            raise ValueError("image size is WIDTHxHEIGHT with both sides >= 64")
        if int(cell.params.get("steps", 8)) < 1:
            raise ValueError("image steps must be >= 1")
    if mode == "idle_return":
        idle.validate(cell.params)
    if mode == "roundtrip" and cell.params.get("check", "asr") not in (
        "asr",
        "voice_pair",
    ):
        raise ValueError("roundtrip check is 'asr' or 'voice_pair'")
    if mode == "roundtrip" and cell.params.get("check") == "voice_pair":
        pair = cell.params.get("instructs")
        if not (
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(p, str) and p for p in pair)
        ):
            raise ValueError(
                "voice_pair needs instructs: two distinct voice descriptions"
            )


def run(cell: Cell, ctx: Ctx) -> Outcome:
    return {
        "embeddings": embed._embeddings,
        "scoring": embed._scoring,
        "rerank": embed._rerank,
        "tts": speech._tts,
        "asr": speech._asr,
        "ocr": vision._ocr,
        "image": vision._image,
        "roundtrip": speech._roundtrip,
        "idle_return": idle.run,
    }[cell.params["mode"]](cell, ctx)


register("modality", run, validate)
