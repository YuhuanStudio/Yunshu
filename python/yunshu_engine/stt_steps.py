"""The one stepped speech-to-text path: a family declares its steps, the engine slices any family the same way.

A transcription holds the MLX thread for as long as its model call runs, and the main LLM cannot decode meanwhile. A
*family* (Qwen3-ASR, Whisper, Cohere Transcribe 2, ...) therefore ships one generator that reproduces its upstream
``generate`` call and ``yield`` s at the places the thread may be handed back. ``ASREngine.transcribe`` asks
``plan(model, audio, kwargs, slice_s)`` for that generator and drives it with ``run_stepped`` (one engine task per
advance); a model no family covers keeps the plain ``generate`` call as one cancellable task. The engine names no family.

The step shape every family follows (what ``yield`` marks):

1. ``load``    the audio is decoded / the features are computed (CPU or one short device task);
2. ``encode``  one audio window through the encoder, at least one yield per window and one every ``slice_s`` inside
               it when a window is longer than a slice (the encoder is iterated layer by layer);
3. ``decode``  the decoder, one yield every ``slice_s`` of tokens (``Pacer.due``), never inside one token;
4. ``window``  a yield between windows, and before any per-window post-processing (word timestamps);
5. return the upstream result object (``STTOutput``), so the engine's result handling does not change.

A step may also yield a ``str``: transcript text that is now final, in order, so a caller can show it before the
call ends (``on_text``). The pieces are a prefix of the returned text up to white space; a family that cannot tell yet
yields none.

``Pacer`` is the only timing primitive: a loop calls ``pacer.due()`` once per token (or layer), yields when it is true and
calls ``pacer.reset()`` after resuming, so a slice is a time budget of the task's own work, not a token count. A family's generator must compute exactly what ``generate``
computes (the transcript is identical sliced or not), which is checked per family against a deterministic decode.

Families that fit the shape without a derived generator beyond their chunk loop: Cohere Transcribe v1 / v2, Qwen3-ASR,
Whisper (these three are implemented), GLM-ASR, Voxtral, Granite Speech, VibeVoice ASR, Qwen2-Audio, MiMo, Moonshine
(an encoder pass and an autoregressive decode per chunk). CTC / transducer families (Parakeet, Canary, SenseVoice,
wav2vec, MMS, FireRed) have one encoder pass and no token loop: their ``generate(chunk_duration=...)`` chunks the audio,
so a generator that calls the model once per chunk with a yield between is enough (not implemented: nothing serves them
yet). A family that needs its own decoding rule (streaming, beam search) keeps the single call.
"""

from __future__ import annotations

import importlib
import math
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any

# modules that define one ``FAMILY`` each; imported on first use so importing the engine does not import mlx_audio
_MODULES = ("asr_steps", "whisper_steps", "cohere_steps")


class Pacer:
    """Time budget of one slice: ``due()`` is true once ``slice_s`` seconds of this task's own work passed since the last
    ``reset()``. Every yield site is ``if pacer.due(): yield; pacer.reset()``: the clock restarts when the generator is
    resumed, so the time the main LLM ran in between never counts against the next slice (one rule for every family)."""

    def __init__(self, slice_s: float) -> None:
        self.slice_s = slice_s
        self._last = time.perf_counter()

    def reset(self) -> None:
        self._last = time.perf_counter()

    def due(self) -> bool:
        return time.perf_counter() - self._last >= self.slice_s


class TextPieces:
    """The new text of a growing token list, decoded over a short window so a long transcript costs no more per token."""

    def __init__(self, decode: Callable[[list[int]], str]) -> None:
        self._decode = decode
        self._start = 0  # window of tokens decoded for context
        self._read = 0  # tokens whose text has been given out

    def new(self, tokens: list[int]) -> str:
        if len(tokens) <= self._read:
            return ""
        before = self._decode(tokens[self._start : self._read])
        full = self._decode(tokens[self._start :])
        if len(full) <= len(before) or full.endswith("\ufffd"):  # half a character
            return ""
        self._start, self._read = self._read, len(tokens)
        return full[len(before) :]


def tee_text(
    steps: Generator[Any, None, Any], on_text: Callable[[str], None] | None
) -> Generator[None, None, Any]:
    """``steps`` with its text pieces handed to ``on_text``; only its pauses are yielded on."""
    while True:
        try:
            item = next(steps)
        except StopIteration as stop:
            return stop.value
        if isinstance(item, str):
            if item and on_text is not None:
                on_text(item)
        else:
            yield


@dataclass(frozen=True)
class Family:
    """One model family's stepped call.

    ``matches(model)``      the loaded model is this family (decided from the class, before any call);
    ``supported(model, audio, kwargs)``  the call is one ``steps`` reproduces (else the plain ``generate`` runs);
    ``steps(model, audio, slice_s, kwargs)``  the generator; it returns what ``model.generate(audio, **kwargs)``
    returns;
    ``always``  the generator also runs (drained in one task) when slicing is off, because the call is not upstream's
    ``generate`` any more (Cohere: language auto-detection and a checked language code), so the answer must not depend on
    ``YUNSHU_AUX_SLICE_MS``."""

    name: str
    matches: Callable[[Any], bool]
    supported: Callable[[Any, Any, dict], bool]
    steps: Callable[[Any, Any, float, dict], Generator[Any, None, Any]]
    always: bool = False
    model_types: tuple[
        str, ...
    ] = ()  # config.json model_type values this family serves (the model card asks by these)
    card: Callable[[dict], dict] | None = (
        None  # extra audio-card fields for such a config
    )


def families() -> list[Family]:
    out: list[Family] = []
    for name in _MODULES:
        mod = importlib.import_module(f"{__package__}.{name}")
        out.append(mod.FAMILY)
    return out


def find(model: Any) -> Family | None:
    """The family that steps ``model``, or None (the model keeps one ``generate`` call)."""
    for fam in families():
        if fam.matches(model):
            return fam
    return None


def card_extras(config: dict) -> dict:
    """Audio-card fields a family adds for this config (languages, detection, word times), else nothing."""
    out: dict = {}
    for fam in families():
        if fam.card is not None and config.get("model_type") in fam.model_types:
            out.update(fam.card(config))
    return out


def plan(
    model: Any, audio: Any, kwargs: dict, slice_s: float
) -> Generator[Any, None, Any] | None:
    """The stepped generator for this call, or None when no family reproduces it."""
    fam = find(model)
    if fam is None or not fam.supported(model, audio, kwargs):
        return None
    if slice_s <= 0:
        if not fam.always:
            return None
        slice_s = math.inf  # never due: only the structural yields remain, and the engine drains them in one task
    return fam.steps(model, audio, slice_s, kwargs)
