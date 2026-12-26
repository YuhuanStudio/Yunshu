"""OmniEngine — serves unified omni models (Qwen3-Omni) with native
Thinker + Talker streaming.

A unified omni model handles text + vision + speech-in and produces text +
speech-out (Talker) in ONE model with a shared context — not an ASR→LLM→TTS
cascade.

A turn is a row of the round driver: the Thinker prefills and decodes there (prefix cache for text-only
prompts, a speech tap collecting the hidden rows the Talker reads), then ``omni_talker`` runs the Talker and
code2wav on the MLX thread between decode rounds and the audio arrives as chunks. Concurrent turns are
concurrent rows. A model_path engine starts a served Engine for the model; a reused model (one omni model,
two endpoints, no second copy) runs on the shared MLX executor thread that owns it, inside generation_stream.

This is the forward differentiation: the only MLX server exposing Qwen3-Omni's
native speech-out.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from . import settings
from .text_utils import detok_segment, final_segment

logger = logging.getLogger(__name__)

AUDIO_SAMPLE_RATE = 24000  # Qwen3-Omni Talker output
SpeakerName = str  # "Ethan" | "Chelsie" | "Aiden" | ... (model-defined)

# Qwen3-Omni Talker speakers (lowercased; the model raises NotImplementedError
# for anything else). Keep in sync with the model's talker_config.speaker_id.
_OMNI_SPEAKERS = {"ethan", "chelsie", "aiden"}
# Friendly aliases so an OpenAI-Realtime voice name (the default is "alloy")
# selects a real Talker speaker instead of crashing — rough gender match, else
# the engine default. This is a convenience map, not a fidelity claim.
_VOICE_ALIASES = {
    "alloy": "ethan",
    "echo": "ethan",
    "onyx": "ethan",
    "ash": "ethan",
    "ballad": "ethan",
    "sage": "ethan",
    "verse": "ethan",
    "fable": "ethan",
    "nova": "chelsie",
    "shimmer": "chelsie",
    "coral": "chelsie",
    "marin": "chelsie",
    "cedar": "ethan",
}


def speaker_names() -> list[str]:
    """The Talker speakers every Omni checkpoint carries (lowercased, sorted)."""
    return sorted(_OMNI_SPEAKERS)


def voice_alias_names() -> list[str]:
    """The OpenAI-style voice names that map onto a Talker speaker (sorted)."""
    return sorted(_VOICE_ALIASES)


def is_valid_speaker(value: str) -> bool:
    """Whether ``value`` names a Talker speaker or one of its voice aliases (case-insensitive)."""
    v = str(value).strip().lower()
    return v in _OMNI_SPEAKERS or v in _VOICE_ALIASES


def _resolve_speaker(
    requested: str | None,
    default: str,
    valid_speakers: set[str] = _OMNI_SPEAKERS,
) -> str:
    """Map a requested voice/speaker to a valid Talker speaker, falling back to
    ``default`` (never raising) so a stray voice name can't crash generation.

    ``valid_speakers`` is the model's own speaker set (lowercased); it defaults
    to the Qwen3-Omni set so the module-level helper stays usable without a
    loaded model, but ``OmniEngine`` passes the set it derived at load time so
    other Talker models with different speakers work too."""
    if not requested:
        return default
    key = requested.strip().lower()
    if key in valid_speakers:
        return key.capitalize()
    if key in _VOICE_ALIASES and _VOICE_ALIASES[key] in valid_speakers:
        return _VOICE_ALIASES[key].capitalize()
    logger.debug("Unknown omni speaker %r — using default %s", requested, default)
    return default


@dataclass
class OmniChunk:
    """One streamed fragment from a unified omni model.

    kind == "text":  data is a decoded text fragment (str)
    kind == "audio": data is a float32 mono ndarray @ 24kHz
    kind == "done":  final chunk; data is a stats dict {first_audio_s, ...}
    """

    kind: Literal["text", "audio", "done"]
    data: Any
    elapsed_s: float = 0.0


def cut_at_limit(generated: list[int], limit: int, stops: set[int]) -> bool:
    """The Thinker used its whole token budget without reaching a stop token."""
    return len(generated) >= limit and generated[-1] not in stops


class OmniEngine:
    """Loads ONE unified omni model (e.g. Qwen3-Omni) resident and streams
    Thinker text + Talker audio. Turns run as round-driver rows."""

    def __init__(
        self,
        model_path: str | None = None,
        speaker: SpeakerName = "Ethan",
        # Thinker budget = the spoken reply's max length (the Talker speaks what the
        # Thinker writes). 8 was a latency micro-opt but truncated real answers mid-
        # sentence ("讲个故事" → it never tells the story) and pushed the model into
        # generic canned replies. Default to a conversational budget; a short reply
        # still stops at its natural EOS, so this only *allows* longer answers. Tune
        # with YUNSHU_OMNI_THINKER_MAX (lower = snappier/shorter, higher = longer).
        thinker_max_new_tokens: int | None = None,
        talker_max_new_tokens: int = 1024,
        talker_temperature: float = 0.9,
        chunk_size: int = 10,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        *,
        model: Any = None,
        processor: Any = None,
        runner: Any = None,
        suppress_ids: list[int] | None = None,
        lease: Any = None,
    ) -> None:
        # Either load from ``model_path`` OR adopt an already-loaded
        # ``(model, processor)`` — the latter lets the voice path reuse the model
        # the gateway already serves (one omni model, two endpoints, no 2nd copy).
        self.model_path = model_path
        self.speaker = speaker
        self.thinker_max = (
            thinker_max_new_tokens
            if thinker_max_new_tokens is not None
            else settings.get("YUNSHU_OMNI_THINKER_MAX")
        )
        self.talker_max = talker_max_new_tokens
        self.talker_temp = talker_temperature
        self.chunk_size = chunk_size
        # Talker output rate — single source of truth consumers (the SSE endpoint
        # and the realtime resampler) read instead of hardcoding 24000. Derived
        # from the model at load() when possible; 24 kHz is the Qwen3-Omni rate.
        self.sample_rate = sample_rate
        self.model: Any = model  # mlx-vlm omni model (dynamic; may be injected)
        self.processor: Any = processor
        # The served engine's BatchRunner (round driver): every Thinker row runs there.
        self._runner: Any = runner
        self._shared = model is not None  # reusing a model we don't own
        self._setup_done = False  # talker check + speakers + kernel prime ran
        self._prev_text_ids: list[int] = []
        # When reusing the gateway's model, its weights live on the shared MLX
        # executor thread (which owns generation_stream / Stream(gpu,1)); all GPU
        # work on it MUST run there. Lazily resolved (kept None for self-loaded).
        self._executor = None
        # Valid Talker speakers — defaults to the Qwen3-Omni set, replaced at
        # load() with the loaded model's own speaker map (model-agnostic).
        self._valid_speakers: set[str] = set(_OMNI_SPEAKERS)
        self._served: Any = None  # the Engine an OmniEngine(path) started
        # token ids the checkpoint's generation_config bans from the Thinker (None: ask the served engine / path)
        self._suppress_ids = suppress_ids
        # () -> async context manager that keeps the shared model loaded for one turn (the model manager's lease)
        self._lease = lease or contextlib.nullcontext

    def _thinker_processors(self) -> list | None:
        """The checkpoint's default ``suppress_tokens`` ban as the Thinker row's logits processor, as the served
        Engine applies it to every chat request (None when the checkpoint declares none)."""
        ids = self._suppress_ids
        if ids is None:
            served = self._served
            if served is not None:
                ids = served._generation_suppress_ids()
            elif self.model_path:
                from .generation_suppress import default_suppress_ids

                ids = default_suppress_ids(
                    self.model_path, getattr(self.processor, "tokenizer", None)
                )
            self._suppress_ids = ids = list(ids or [])
        if not ids:
            return None
        from .batch_runner import TokenMaskProcessor

        kw: dict[str, Any] = {
            "suppress": ids,
            "min_tokens": 0,
            "ignore_eos": False,
            "top_n_sigma": None,
        }
        if not TokenMaskProcessor.active(**kw):
            return None
        eos = list(self._runner.stop_tokens or ()) if self._runner is not None else []
        return [TokenMaskProcessor(eos_ids=eos, **kw)]

    def _neutralized(self, conv: list[dict]) -> list[dict]:
        """``conv`` with the template's structural special-token strings defused in the user's text (the served
        Engine does this for every chat request), so a spoken or typed ``<|im_end|>`` cannot close the turn."""
        from .special_tokens import neutralize_special_text

        return neutralize_special_text(
            conv, getattr(self.processor, "tokenizer", self.processor)
        )

    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def valid_speakers(self) -> set[str]:
        """The loaded model's speaker set (lowercased). Until load(), the
        Qwen3-Omni default set."""
        return set(self._valid_speakers)

    def resolve_speaker(self, requested: str | None) -> str | None:
        """Resolve a requested voice to a canonical Talker speaker.

        Returns the default speaker when ``requested`` is empty, the canonical
        capitalized name when it's a valid speaker or a known alias, and ``None``
        when a non-empty ``requested`` is unrecognized — letting the API layer
        return a 400 (vs _normalize_speaker, which silently falls back so
        generation can't crash on a stray name)."""
        if not requested:
            return self.speaker
        key = requested.strip().lower()
        if key in self._valid_speakers:
            return key.capitalize()
        if key in _VOICE_ALIASES and _VOICE_ALIASES[key] in self._valid_speakers:
            return _VOICE_ALIASES[key].capitalize()
        return None

    def load(self) -> None:
        """One-time setup (Talker check, speaker map) on the model this engine holds. Idempotent.

        The model is the served engine's: injected, or built by ``aload`` from ``model_path``."""
        if self._setup_done:
            return
        if self.model is None:
            if not self.model_path:
                raise ValueError(
                    "OmniEngine needs a model_path or an injected model+processor."
                )
            raise RuntimeError("OmniEngine has no model yet: await aload() first.")
        if not getattr(self.model, "has_talker", False):
            raise ValueError(
                f"{self.model_path} has no Talker — not a unified-omni model. "
                "OmniEngine requires a Thinker+Talker model (e.g. Qwen3-Omni)."
            )
        # Derive the model's own speaker set (model-agnostic, not the hardcoded
        # Qwen names) from config.talker_config.speaker_id; keep the default set
        # as a fallback for models that don't publish one.
        talker_cfg = getattr(getattr(self.model, "config", None), "talker_config", None)
        speaker_map = getattr(talker_cfg, "speaker_id", None) if talker_cfg else None
        if speaker_map:
            self._valid_speakers = {str(s).lower() for s in speaker_map}
            logger.info("OmniEngine speakers: %s", sorted(self._valid_speakers))
        self._setup_done = True
        logger.info("OmniEngine ready (talker present, round-driver Thinker).")

    async def aload(self) -> None:
        """Make the engine ready: a model_path engine starts a served Engine for it (the round driver hosts the
        Thinker), a reused model only runs the setup, on the thread that owns the model."""
        if self._setup_done:
            return
        if self.model is None:
            if not self.model_path:
                raise ValueError(
                    "OmniEngine needs a model_path or an injected model+processor."
                )
            from .engine import Engine

            logger.info("OmniEngine serving %s on the round driver …", self.model_path)
            served = Engine(self.model_path)
            await served.start()
            self._served = served
            self.model, self.processor = served._model, served._processor
            self._runner = served._batch_runner
            self._shared = True
        if self._runner is None:
            raise RuntimeError(
                "OmniEngine needs the served engine's runner (round driver) for the Thinker."
            )
        await asyncio.get_running_loop().run_in_executor(
            self._get_executor(), self.load
        )

    async def aclose(self) -> None:
        """Stop the served Engine this OmniEngine started (a reused model is not ours and is left alone)."""
        served, self._served = self._served, None
        if served is not None:
            await served.stop()
            self.model = self.processor = self._runner = None
            self._shared = False
            self._setup_done = False

    async def warmup(self, rounds: int = 2) -> float:
        """Load + run throwaway generations so the user's FIRST real request is
        warm (~2.4s), not cold (~30s). Returns seconds taken.

        Measured (Qwen3-Omni-30B-A3B-4bit / M3 Max): the cold cost is ~30s of
        model load + kernel JIT, plus a *separate* one-time ~4s tax on the very
        first generation that a single warmup pass does NOT absorb. Steady-state
        is ~2.4s and is prompt-shape-independent. So warmup runs TWO passes by
        default: pass 1 pays load+JIT, pass 2 pays the first-generation tax —
        leaving the real first request genuinely at steady state. This is just
        priming a resident model (the standard thing every model server does),
        not benchmarking sleight-of-hand.

        The text passes do NOT compile the audio-ENCODER kernels (those only run
        when speech is fed in). For a speech-to-speech server that leaves the very
        first audio-in turn paying a ~0.5s JIT tax (measured: 1.8s vs 1.3s steady
        on M3 Max). So warmup also runs ONE audio-in pass with a short throwaway
        clip, priming the encoder path too."""
        # Kernels compile on FIRST use regardless of reply length, so warmup caps
        # the Thinker hard: priming a full ~256-token reply just to JIT the kernels
        # made boot needlessly slow (a 256-token reply is ~1000 Talker steps).
        warmup_thinker_max = 8
        start = asyncio.get_running_loop().time()
        await self.aload()
        # Nobody asked for these (B-137): they prime kernels, so they are not finished requests and
        # must not enter the totals, the hit rate or /metrics.
        from .request_tracker import not_counted

        with not_counted():
            for _ in range(max(1, rounds)):
                async for _chunk in self.stream(
                    "Hello, please say a short greeting out loud.",
                    thinker_max_new_tokens=warmup_thinker_max,
                ):
                    pass  # discard — we only want kernels compiled and the path primed
            # One audio-in pass to compile the speech-encoder kernels (best-effort).
            audio_path = self._make_warmup_audio()
            if audio_path is not None:
                try:
                    async for _chunk in self.stream(
                        "Respond to the user.",
                        audio_path=audio_path,
                        thinker_max_new_tokens=warmup_thinker_max,
                    ):
                        pass
                except Exception:  # noqa: BLE001 — encoder priming is best-effort
                    logger.warning(
                        "OmniEngine audio-in warmup failed; first speech turn may be cold",
                        exc_info=True,
                    )
                finally:
                    import contextlib
                    import os

                    with contextlib.suppress(OSError):
                        os.unlink(audio_path)
        elapsed = asyncio.get_running_loop().time() - start
        logger.info(
            "OmniEngine warmup done in %.1fs (first request now warm).", elapsed
        )
        return elapsed

    def _make_warmup_audio(self) -> str | None:
        """Write a short, near-silent throwaway WAV for audio-encoder priming.
        Content is irrelevant — only the encoder kernels (shape-dependent) need
        to compile. Returns the temp path, or None if writing fails."""
        import tempfile
        import wave

        try:
            rate = 16000
            samples = np.zeros(rate // 2, dtype="<i2")  # 0.5s silence
            fd, path = tempfile.mkstemp(suffix=".wav")
            import os

            os.close(fd)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(rate)
                wf.writeframes(samples.tobytes())
            return path
        except Exception:  # noqa: BLE001
            logger.debug("warmup audio synthesis failed", exc_info=True)
            return None

    async def stream(self, text: str, *args: Any, **kwargs: Any):
        """One turn (``_stream_turn``), with the shared model held loaded for it."""
        async with getattr(self, "_lease", contextlib.nullcontext)():
            async with contextlib.aclosing(
                self._stream_turn(text, *args, **kwargs)
            ) as turn:
                async for chunk in turn:
                    yield chunk

    async def _stream_turn(
        self,
        text: str,
        image_path: str | None = None,
        audio_path: str | None = None,
        speaker: SpeakerName | None = None,
        thinker_max_new_tokens: int | None = None,
        cancel: threading.Event | None = None,
        video_path: str | None = None,
        cache_store: bool = True,
        history: list[dict] | None = None,
        sampling: dict | None = None,
    ) -> AsyncGenerator[OmniChunk]:
        """Stream Thinker text + Talker audio for one turn (concurrent turns are concurrent driver rows).
        Setting ``cancel`` stops the generation before its next step. ``cache_store=False`` (the
        ``X-Yunshu-Cache-Store: off`` header): the Thinker row looks its prefix up and stores nothing.
        ``history`` holds the earlier turns (``{"role": "user" | "assistant", "content": str}``), so a conversation keeps its
        context and its prefix reuses the APC; ``sampling`` (temperature, top_p, top_k, min_p, seed) is the Thinker row's
        own sampler, greedy when absent.

        Yields OmniChunks: text fragments, then audio chunks, then a final
        ``done`` chunk with latency stats.
        """
        loop = asyncio.get_running_loop()
        await self.aload()
        spk = _resolve_speaker(
            speaker or self.speaker, self.speaker, self._valid_speakers
        )
        tmax = (
            thinker_max_new_tokens
            if thinker_max_new_tokens is not None
            else self.thinker_max
        )
        conv = self._neutralized(
            [
                *[{"role": m["role"], "content": m["content"]} for m in history or ()],
                {
                    "role": "user",
                    "content": _build_content(text, image_path, audio_path, video_path),
                },
            ]
        )
        start = loop.time()
        first_audio: float | None = None
        audio_samples = 0
        finish_reason = "stop"
        async with contextlib.aclosing(
            self._iter_materialized(conv, spk, tmax, cancel, cache_store, sampling)
        ) as turn:
            async for kind, data in turn:
                now = loop.time() - start
                if kind == "cut":
                    finish_reason = "length"
                elif kind == "text":
                    if data:
                        yield OmniChunk("text", data, now)
                elif kind == "audio":
                    if first_audio is None:
                        first_audio = now
                    audio_samples += len(data)
                    yield OmniChunk("audio", data, now)
        yield OmniChunk(
            "done",
            {
                "first_audio_s": first_audio,
                "audio_seconds": audio_samples / self.sample_rate,
                "total_s": loop.time() - start,
                "finish_reason": finish_reason,
            },
            loop.time() - start,
        )

    def _get_executor(self):
        """The shared single-thread MLX executor (owns generation_stream). Lazily
        resolved so OmniEngine construction stays side-effect-free."""
        if self._executor is None:
            from .mlx_executor import get_mlx_executor

            self._executor = get_mlx_executor()
        return self._executor

    async def _iter_materialized(
        self,
        conv: list[dict],
        spk: str,
        tmax: int,
        cancel: threading.Event | None = None,
        cache_store: bool = True,
        sampling: dict | None = None,
    ):
        """Yield (kind, cpu_data): str text, float32 numpy audio. The Thinker is a round-driver row; the Talker and
        code2wav run on the MLX thread between decode rounds."""
        async with contextlib.aclosing(
            self._iter_driver(conv, spk, tmax, cancel, cache_store, sampling)
        ) as turn:
            async for item in turn:
                yield item

    def _prepare_driver(self, conv: list[dict], with_tap: bool = True):
        """On the MLX thread: the Thinker row's inputs (prompt ids, prompt kwargs, speech tap) for one turn."""
        import mlx.core as mx

        from .mrope import clear_rope_state
        from .omni_talker import speech_tap_for

        mi, _ = _prepare_inputs(self.processor, conv)
        input_ids = mi["input_ids"]
        ids = [int(t) for t in input_ids[0].tolist()]
        mm = {
            k: mi[k]
            for k in (
                "input_features",
                "feature_attention_mask",
                "audio_feature_lengths",
                "pixel_values",
                "pixel_values_videos",
                "image_grid_thw",
                "video_grid_thw",
            )
            if mi.get(k) is not None
        }
        tap = speech_tap_for(self.model, ids) if with_tap else None
        pkw = None
        if mm:
            if not self._runner.busy():
                clear_rope_state(self.model)
            embed = self.model.thinker.get_input_embeddings(input_ids, **mm)
            data = {
                k: v
                for k, v in mi.items()
                if k not in ("input_ids", "pixel_values", "attention_mask")
            }
            pkw = {
                **data,
                **{k: v for k, v in embed.to_dict().items() if v is not None},
            }
            mx.eval(list(pkw.values()))
        salt = None
        if mm:
            # Placeholder token ids do not identify what was heard or seen: every processor media input goes into
            # the APC namespace of this row (with the model / processor identity, as the served Engine's rows do).
            from mlx_vlm.apc import semantic_extra_hash

            salt = semantic_extra_hash(
                media={
                    **mm,
                    "second_per_grid_ts": mi.get("second_per_grid_ts"),
                    "yunshu_media_boundary_schema": "omni-media-v1",
                },
                model=self.model.thinker,
                processor=self.processor,
            )
        return input_ids, ids, pkw, tap, salt

    async def transcribe(self, *args: Any, **kwargs: Any) -> str:
        """``_transcribe_turn``, with the shared model held loaded for it."""
        async with getattr(self, "_lease", contextlib.nullcontext)():
            return await self._transcribe_turn(*args, **kwargs)

    async def _transcribe_turn(
        self,
        audio_path: str,
        max_new_tokens: int = 256,
        cancel: threading.Event | None = None,
        on_text: Any = None,
    ) -> str:
        """The words spoken in ``audio_path``, from the Thinker that already hears audio (a driver row, no speech tap, no Talker)."""
        import mlx.core as mx

        from .mlx_executor import generation_stream

        await self.aload()
        loop = asyncio.get_running_loop()
        ex = getattr(self._runner, "_executor", None) or self._get_executor()
        conv = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio_path},
                    {"type": "text", "text": _TRANSCRIBE_PROMPT},
                ],
            }
        ]

        def _prep():
            with mx.stream(generation_stream()):
                return self._prepare_driver(conv, with_tap=False)

        _, ids, pkw, _, salt = await loop.run_in_executor(ex, _prep)
        stops = set(
            self._runner.stop_tokens or {int(self.model.config.im_end_token_id)}
        )
        text = _ThinkerText(self.processor, stops)

        out: list[str] = []
        async for t in self._runner.aiter_tokens(
            ids,
            max_tokens=max_new_tokens,
            temperature=0.0,
            prompt_kwargs=pkw,
            apc_semantic_hash=salt,
            cancel_event=cancel,
            allow_draft=False,
            logits_processors=self._thinker_processors(),
        ):
            out.append(text.feed(int(t)))
            if on_text is not None and out[-1]:
                on_text(out[-1])
        out.append(text.finish())
        return "".join(out).strip()

    async def _iter_driver(
        self,
        conv: list[dict],
        spk: str,
        tmax: int,
        cancel: threading.Event | None = None,
        cache_store: bool = True,
        sampling: dict | None = None,
    ):
        """The Thinker as a round-driver row, then the Talker + code2wav on the MLX thread (``omni_talker``)."""
        import mlx.core as mx

        from . import engagement
        from .mlx_executor import generation_stream
        from .omni_talker import scatter_hidden, talker_audio_stream, thinker_ids

        loop = asyncio.get_running_loop()
        ex = getattr(self._runner, "_executor", None) or self._get_executor()

        def _prep():
            with mx.stream(generation_stream()):
                return self._prepare_driver(conv)

        input_ids, ids, pkw, tap, salt = await loop.run_in_executor(ex, _prep)
        event = (
            threading.Event()
        )  # private: set on every exit so the row never decodes on for a gone consumer
        if not cache_store:
            event.cache_store = False  # type: ignore[attr-defined]  # the engines read it from the event (request_tracker does the same)
        queue: asyncio.Queue = asyncio.Queue()

        async def _think() -> list[int]:
            out: list[int] = []
            try:
                async for t in self._runner.aiter_tokens(
                    ids,
                    max_tokens=tmax,
                    prompt_kwargs=pkw,
                    apc_semantic_hash=salt,
                    cancel_event=event,
                    speech_tap=tap,
                    allow_draft=False,
                    logits_processors=self._thinker_processors(),
                    **{"temperature": 0.0, **(sampling or {})},
                ):
                    out.append(int(t))
                    queue.put_nowait(int(t))
            finally:
                queue.put_nowait(None)
            return out

        gen = None
        gen_open = False
        think = asyncio.ensure_future(_think())
        # every exit path (cancel, break, error) retrieves the Thinker's outcome, so a
        # failure after a disconnect is never an "exception was never retrieved"
        think.add_done_callback(lambda f: f.cancelled() or f.exception())
        try:
            eos = int(self.model.config.im_end_token_id)
            stops = set(self._runner.stop_tokens or {eos})
            text_stream = _ThinkerText(self.processor, stops)
            while True:
                if cancel is not None and cancel.is_set():
                    event.set()
                try:
                    tok = await asyncio.wait_for(queue.get(), 0.05)
                except TimeoutError:
                    continue
                if tok is None:
                    break
                if cancel is not None and cancel.is_set():
                    event.set()
                    continue
                delta = text_stream.feed(tok)
                if delta:
                    yield ("text", delta)
            generated = await think
            if event.is_set() or (cancel is not None and cancel.is_set()):
                return
            if cut_at_limit(generated, tmax, stops):
                yield ("cut", None)
            generated = thinker_ids(generated, tmax, eos, stops)
            engagement.count("omni_thinker_on_driver")
            self._prev_text_ids = list(generated)
            tail = text_stream.finish()
            if tail:
                yield ("text", tail)

            def _start():
                with mx.stream(generation_stream()):
                    seq = mx.concatenate(
                        [input_ids, mx.array(generated, dtype=input_ids.dtype)[None]],
                        axis=1,
                    )
                    embed_all = self.model.thinker.language_model.model.embed_tokens(
                        seq
                    )
                    hidden = scatter_hidden(
                        tap.rows(), tap.positions, int(seq.shape[1]), embed_all.dtype
                    )
                    return talker_audio_stream(
                        self.model,
                        input_ids,
                        seq,
                        hidden,
                        embed_all,
                        speaker=spk,
                        talker_max_new_tokens=self.talker_max,
                        talker_temperature=self.talker_temp,
                        chunk_size=self.chunk_size,
                        per_frame=True,
                    )

            gen = await loop.run_in_executor(ex, _start)
            gen_open = True
            done = object()
            idle = object()

            def _step():
                with mx.stream(generation_stream()):
                    try:
                        wav = next(gen)
                    except StopIteration:
                        return done
                    if wav is None:
                        return idle  # one Talker frame done, no chunk yet: give the thread back to the driver
                    return ("audio", np.asarray(wav, dtype=np.float32).reshape(-1))

            while True:
                if cancel is not None and cancel.is_set():
                    return
                item = await loop.run_in_executor(ex, _step)
                if item is done:
                    gen_open = False
                    return
                if item is idle:
                    continue
                yield item
        finally:
            # a cancelled or disconnected consumer: stop the Thinker row, close the Talker on the MLX thread
            event.set()
            if not think.done():
                think.cancel()  # its row is released at the next slice
            if gen_open and gen is not None:
                ex.submit(gen.close)


def _fresh_detokenizer(tok: Any) -> Any:
    """A new streaming detokenizer for ONE request (never pooled, never reset and reused).

    An mlx-lm ``TokenizerWrapper`` returns a fresh copy from ``.detokenizer``. The Omni processor carries a raw
    Hugging Face tokenizer instead, so it is wrapped in mlx-lm's ``TokenizerWrapper`` (once per tokenizer, the
    wrapper builds its detokenizer template up front) and each request takes a fresh copy from that."""
    if hasattr(tok, "detokenizer"):
        return tok.detokenizer
    wrapper = getattr(tok, "_yunshu_tokenizer_wrapper", None)
    if wrapper is None:
        from mlx_lm.tokenizer_utils import TokenizerWrapper

        wrapper = TokenizerWrapper(tok)
        with contextlib.suppress(AttributeError):
            tok._yunshu_tokenizer_wrapper = wrapper
    return wrapper.detokenizer


class _ThinkerText:
    """The Thinker's reply text from ONE per-request streaming detokenizer (never pooled, never reset and reused).

    Work is O(n) in the reply length. The streamed text and the final tail come from the same detokenizer, so
    their concatenation is the final text. The newest token is held back one step: when the row ends on a stop
    token, that token is trimmed (``thinker_ids`` replaces it with the end token) and so is never streamed."""

    def __init__(self, processor: Any, stops: set[int]):
        tok = getattr(processor, "tokenizer", processor)
        self._detok = _fresh_detokenizer(tok)
        self._detok.reset()  # a fresh object per request; reset() only clears the new one
        self._stops = stops
        self._special = set(getattr(tok, "all_special_ids", None) or ())
        self._held: int | None = None

    def _push(self, tok: int) -> str:
        if tok in self._special:
            return ""
        return str(detok_segment(self._detok, tok))

    def feed(self, tok: int) -> str:
        out = self._push(self._held) if self._held is not None else ""
        self._held = tok
        return out

    def finish(self) -> str:
        out = ""
        if self._held is not None and self._held not in self._stops:
            out = self._push(self._held)
        self._held = None
        return out + final_segment(self._detok)


_TRANSCRIBE_PROMPT = "Transcribe the audio verbatim. Output only the spoken words."


def _load_videos(conv: list[dict]) -> list[dict]:
    """The conversation with every ``video`` path read into the (T, C, H, W) frame array the video processor takes."""
    from mlx_vlm.utils import load_video

    out = []
    for msg in conv:
        parts = msg.get("content")
        if isinstance(parts, list) and any(
            p.get("type") == "video" and isinstance(p.get("video"), str) for p in parts
        ):
            parts = [
                {**p, "video": load_video(p["video"])[0]}
                if p.get("type") == "video" and isinstance(p.get("video"), str)
                else p
                for p in parts
            ]
            msg = {**msg, "content": parts}
        out.append(msg)
    return out


def _prepare_inputs(processor: Any, conv: list[dict]) -> Any:
    from mlx_vlm.models.qwen3_omni_moe.omni_utils import prepare_omni_inputs

    return prepare_omni_inputs(processor, _load_videos(conv))


def _build_content(
    text: str,
    image_path: str | None,
    audio_path: str | None,
    video_path: str | None = None,
) -> list[dict]:
    c: list[dict] = []
    if audio_path:
        c.append({"type": "audio", "audio": audio_path})
    if image_path:
        c.append({"type": "image", "image": image_path})
    if video_path:
        c.append({"type": "video", "video": video_path})
    c.append({"type": "text", "text": text})
    return c
