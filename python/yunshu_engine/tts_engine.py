# Patches upstream (MIT): mlx-audio fish_drama3 Model._frames, stopped between frames (tracked in vendor.json).
"""MLX-native text-to-speech engine (mlx-audio)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os as _os
import threading
import time
from collections.abc import Iterable
from typing import Any

import numpy as np

from yunshu_common.extras import install_hint

logger = logging.getLogger(__name__)

from .active_tracking import tracks_active, tracks_active_gen
from .audio_wav import (
    DEFAULT_SAMPLE_RATE,
    audio_to_wav_bytes,
    make_wav_header,
    materialize_ref_audio,
)
from .engine_work import OwnDraws
from .modality_engine import ModalityEngine
from .serving.one_at_a_time import OneAtATime
from .speech_traits import SpeechTraits, speech_traits
from .tts_language import (
    first_sentence_apart,
    lang_code,
    set_language,
)
from .types import EngineConfig
from .voice_catalog import PRESET_VOICES, named_voices

# Qwen3-TTS decodes at most this many codec frames per segment. mlx-audio <= 0.5 defaults
# to it; 0.6+ defaults ``max_tokens=None`` -> the checkpoint's generation_config.json, else
# 2048, which truncates long speech. Passed explicitly whenever the model leaves it open.
TTS_DEFAULT_MAX_TOKENS = 4096


def _tts_default_max_tokens(model_path: str, gen_params, text: str = "") -> int | None:
    """The ``max_tokens`` to pass to a TTS ``generate()`` for a request that names none, or None to
    pass nothing. It follows the text's length (16 per character, generous: the model stops at its
    own end of speech), never below 4096 nor the model's own default, so long text is not cut at a
    model's small number (ArkTTS 512). A checkpoint that sets ``max_new_tokens`` / ``max_tokens`` in
    generation_config.json keeps it (upstream reads it when None)."""
    param = gen_params.get("max_tokens")
    if param is None:
        return None
    try:
        import json as _json
        import os as _os

        cfg_path = _os.path.join(model_path, "generation_config.json")
        if model_path and _os.path.isfile(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                cfg = _json.load(f)
            if isinstance(cfg, dict) and (
                cfg.get("max_new_tokens") or cfg.get("max_tokens")
            ):
                return None
    except Exception:  # noqa: BLE001 - unreadable config: use our default
        pass
    own = param.default if isinstance(param.default, int) else 0
    floor = max(own, TTS_DEFAULT_MAX_TOKENS)
    return max(floor, min(32768, 16 * len(text)))


def _hit_limit(result: Any, limit: int | None) -> bool:
    """A segment that used every token it was allowed was cut, not finished."""
    used = getattr(result, "token_count", None)
    return bool(limit and isinstance(used, int) and used >= limit)


class SpeechWav(bytes):
    """A WAV reply that knows whether the model ran out of tokens before the text ended."""

    cut: bool = False


# ── Voice catalogue ───────────────────────────────────────────────────────────

DEFAULT_VOICES: list[str] = list(PRESET_VOICES)


def list_voices(engines: Iterable[Any] = ()) -> list[str]:
    """Return available TTS voice names.

    The first of ``engines`` (the caller's loaded engines) that exposes
    ``list_voices`` defines the catalogue; otherwise the built-in DEFAULT_VOICES.
    The engine package never looks engines up itself (no reverse import).
    """
    for engine in engines:
        if engine is not None and hasattr(engine, "list_voices"):
            return engine.list_voices()
    return list(DEFAULT_VOICES)


def _resample_for_speed(audio: np.ndarray, speed: float) -> np.ndarray:
    """Change playback rate for models without native speed control
    (speed>1 -> fewer samples = faster)."""
    import scipy.signal

    return np.asarray(scipy.signal.resample(audio, max(1, round(len(audio) / speed))))


# chunks a read-ahead holds for a listener that does not read: 4096 of a third of a second each, over 20 minutes
_read_ahead_chunks = 4096


async def _read_ahead(source):
    """``source`` consumed as fast as it produces and handed on at the listener's pace, so what it holds while
    producing (a model's one-request lock) is not held while the listener is slow."""
    queue: asyncio.Queue = asyncio.Queue()
    end = object()

    async def fill():
        try:
            async with contextlib.aclosing(source) as made:
                async for item in made:
                    if queue.qsize() >= _read_ahead_chunks:
                        raise RuntimeError("the listener stopped reading the speech")
                    queue.put_nowait(item)
        finally:
            queue.put_nowait(end)

    task = asyncio.create_task(fill())
    try:
        while (item := await queue.get()) is not end:
            yield item
        await task
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


class _Left(threading.Event):
    """An event that also counts as set once ``event`` (the request's cancel event) is."""

    def __init__(self, event: Any) -> None:
        super().__init__()
        self._event = event

    def is_set(self) -> bool:
        return super().is_set() or (self._event is not None and self._event.is_set())


@contextlib.contextmanager
def _stops_between_frames(model: Any, cancelled: threading.Event):
    """A reply made in one pass yields only when a whole segment is done, seconds after its client left. The model's
    frame loop is asked between two frames instead; the frames themselves pass through untouched."""
    name = _traits(model).frame_loop
    loop = getattr(model, name, None) if name else None
    if loop is None:
        yield
        return

    def frames(*args, **kwargs):
        for frame in loop(*args, **kwargs):
            if cancelled.is_set():
                raise asyncio.CancelledError("speech synthesis cancelled")
            yield frame

    own = name in vars(model)
    setattr(model, name, frames)
    try:
        yield
    finally:
        if own:
            setattr(model, name, loop)
        else:
            delattr(model, name)


def _reset_codec(model: Any) -> None:
    """On the MLX thread, before a synthesis: a streaming codec decoder (CSM's) keeps its state on the model, and
    upstream resets it only when streaming, so one request's audio would be decoded into the next one's."""
    decoder = getattr(model, "_streaming_decoder", None)
    if decoder is not None:
        decoder.reset()


def _generator_of(model: Any):
    """``model.generate``; a separate ``stream_generate`` only where ``generate`` cannot be asked to stream
    (Orpheus and Chatterbox Turbo's forces streaming whatever was asked)."""
    import inspect

    stream = getattr(model, "stream_generate", None)
    if (
        callable(stream)
        and "stream" not in inspect.signature(model.generate).parameters
    ):
        return stream
    return model.generate


def _reference(model: Any, ref: Any) -> Any:
    """The reference recording as ``model.generate`` takes it: mlx-audio's own rule (``generate_audio``). A model
    that reads the file itself gets the path, every other one the samples (S2 Pro fails on a path)."""
    if (
        not isinstance(ref, str)
        or getattr(model, "preserve_ref_audio_path", False) is True
    ):
        return ref
    if not _os.path.exists(ref):
        return ref
    from mlx_audio.utils import load_audio

    spark = getattr(model, "model_type", None) == "spark"
    return load_audio(ref, sample_rate=model.sample_rate, volume_normalize=spark)


async def _read_reference(model: Any, gen_kwargs: dict[str, Any]) -> None:
    """Decode the reference recording of a request (no GPU work) on a worker thread: a long one takes seconds, and
    neither the event loop nor the MLX thread waits for it. Call it where the temporary file is deleted afterwards."""
    if gen_kwargs.get("ref_audio"):
        gen_kwargs["ref_audio"] = await asyncio.to_thread(
            _reference, model, gen_kwargs["ref_audio"]
        )


def _traits(model: Any) -> SpeechTraits:
    kind = getattr(getattr(model, "config", None), "model_type", None)
    module = type(model).__module__
    if module.startswith("mlx_audio.tts.models."):
        # the family is the implementation: a config may name no model_type, or an alias (csm)
        kind = module.split(".")[3]
    return speech_traits(kind)


class TTSEngine(ModalityEngine):
    """MLX-native Text-to-Speech engine using mlx-audio.

    Architecture:
    - Lazy import of mlx_audio (avoids import errors if not installed)
    - All GPU work on shared MLX executor (prevents Metal stream conflicts)
    - model.generate() returns iterable of audio results
    """

    modality = "tts"

    def __init__(self, model_path: str, config: EngineConfig | None = None) -> None:
        super().__init__(model_path)
        self._model = None
        # Metrics (protected by _stats_lock for thread safety)
        self._stats_lock = threading.Lock()
        self._synth_count = 0
        self._stream_count = 0
        self._total_synth_ms = 0.0
        self._total_stream_ms = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def sample_rate(self) -> int:
        """The loaded model's TRUE output sample rate (Hz).

        The streaming TTS route hardcoded 24000 in its SSE header
        event + X-Sample-Rate, but models vary (dia=44100, voxcpm/indextts are
        config-driven). Exposing the real rate lets the route advertise it correctly so
        non-24k output isn't played at the wrong speed/pitch.
        """
        return int(getattr(self._model, "sample_rate", DEFAULT_SAMPLE_RATE))

    def _load_sync(self) -> None:
        """Load the TTS model (sync, called from executor)."""
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError as e:
            raise ImportError(
                f"mlx-audio is required for TTS. Install it with: {install_hint('audio')}"
            ) from e

        from .asr_engine import mlx_audio_names
        from .audio_patches import install_tts

        install_tts()  # mlx-audio fixes after the 0.5.9 pin (Kokoro local voices)

        # Extra checkpoint tensors may be ignored; a model parameter without one fails the load
        # (a blanket strict=False retry would serve it randomly initialised).
        from .checkpoint_keys import lenient_extras_load

        with lenient_extras_load():
            self._model = load_model(
                self._model_path, strict=True, **mlx_audio_names(self._model_path)
            )

        logger.info(f"TTS engine loaded: {self._model_path}")

    def _release(self) -> None:
        self._model = None

    # OpenAI's stock voice names, mapped onto the closest Kokoro voice pack
    OPENAI_VOICE_ALIASES = {
        "alloy": "af_alloy",
        "echo": "am_echo",
        "fable": "bm_fable",
        "onyx": "am_onyx",
        "nova": "af_nova",
        "shimmer": "af_sky",
        "ash": "am_adam",
        "ballad": "bf_emma",
        "coral": "af_bella",
        "sage": "af_sarah",
        "verse": "am_michael",
        "marin": "af_sky",
        "cedar": "am_adam",
    }

    def clone_blocker(self, ref_text: str | None) -> str | None:
        """Why this model cannot clone a voice from a reference recording right now, else None."""
        import inspect

        model = self._model
        if model is None:
            return "TTS model is not loaded"
        if "ref_audio" not in inspect.signature(model.generate).parameters:
            return "This TTS model cannot clone voices; choose a model with ref_audio support or a built-in voice"
        config = getattr(model, "config", None)
        if _traits(model).reference_needs_text and not ref_text:
            return "This model requires ref_text for each reference recording"
        if getattr(config, "model_type", None) == "qwen3_tts":
            if getattr(config, "tts_model_type", "base") != "base":
                return "Qwen3-TTS CustomVoice/VoiceDesign ignore reference cloning; choose a Base model"
            if not ref_text:
                return "Qwen3-TTS Base requires ref_text; provide the sample transcript at enrollment or in the speech request"
        return None

    @property
    def takes_default_instruct(self) -> bool:
        """False for a model that rejects a voice description (Drama-3 takes delivery cues inside the text), so
        a route must not make one up for it."""
        traits = _traits(self._model)
        return traits.instruct and traits.default_instruct

    @property
    def has_named_voices(self) -> bool:
        """False for a model whose speaker is whatever it samples unless it is given a reference recording."""
        model = self._model
        if model is not None:
            import inspect

            config = getattr(model, "config", None)
            if "voice" not in inspect.signature(model.generate).parameters or (
                getattr(config, "model_type", None) == "qwen3_tts"
                and getattr(config, "tts_model_type", "base") == "base"
            ):
                return False
        return _traits(model).named_voices

    @property
    def splits_long_text(self) -> bool:
        """True for a model that chunks long text itself and carries the speaker from chunk to chunk: splitting it
        outside would give every piece a new speaker."""
        return _traits(self._model).chunks_long_text

    def _one_at_a_time(
        self, streaming: bool = False
    ) -> contextlib.AbstractAsyncContextManager:
        """Drama-3 decodes audio with streaming state held in the model's codec, and generate() resets it: two
        requests taking turns on the MLX thread would decode into each other's state. Such a model runs one
        request at a time."""
        traits = _traits(self._model)
        if not (traits.codec_keeps_state or (streaming and traits.stream_keeps_state)):
            return contextlib.nullcontext()
        lock = getattr(self, "_codec_lock", None)
        if lock is None:
            lock = self._codec_lock = OneAtATime()
        return lock

    _SAMPLING = ("temperature", "top_k", "top_p", "repetition_penalty", "max_tokens")

    def check_options(self, **options: Any) -> None:
        """ValueError for a sampling option the client set that this model's ``generate`` does not have: upstream
        swallows it in ``**kwargs``, so the client changed a control and heard no difference."""
        import inspect

        if self._model is None:
            return
        have = inspect.signature(self._model.generate).parameters
        ignored = [
            name
            for name in self._SAMPLING
            if options.get(name) is not None and name not in have
        ]
        if ignored:
            raise ValueError(
                f"{self.model_name} has no {', '.join(ignored)}: leave it out"
            )

    def _speakers(self) -> list[str]:
        model = self._model
        got = getattr(model, "supported_speakers", None)
        return [str(v) for v in got] if isinstance(got, (list, tuple)) else []

    def _voice_packs(self) -> list[str]:
        root = getattr(self, "_model_path", "") or ""
        packs = _os.path.join(root, "voices")
        if not root or not _os.path.isdir(packs):
            return []
        return sorted(
            f[: -len(".safetensors")]
            for f in _os.listdir(packs)
            if f.endswith(".safetensors")
        )

    def _resolve_voice(self, voice: str | None) -> str | None:
        """A model with local voice packs (Kokoro) takes a pack name: an OpenAI name maps to its pack and an unknown
        name is the caller's error (400), not a missing-file 500 from the pipeline."""
        if not voice or "," in voice:
            return voice
        speakers = self._speakers()
        if speakers and not self._voice_packs():
            # a model with named speakers (Qwen3-TTS CustomVoice): OpenAI's voice names mean "any", so its first one
            if voice.lower() in {v.lower() for v in speakers}:
                return voice
            if voice.lower() in self.OPENAI_VOICE_ALIASES:
                return speakers[0]
            raise ValueError(
                f"unknown voice {voice!r}; available: {', '.join(speakers)}"
            )
        have = set(self._voice_packs())
        if not have:
            return voice
        if voice in have:
            return voice
        alias = self.OPENAI_VOICE_ALIASES.get(voice.lower())
        if alias in have:
            return alias
        raise ValueError(
            f"unknown voice {voice!r}; available: {', '.join(sorted(have)[:12])}"
            + (" ..." if len(have) > 12 else "")
        )

    def workspace_bytes(self, entry: str, params: dict) -> int:
        """Working set by the characters of the text, for the measured families (Kokoro, Qwen3-TTS); 0 for the rest."""
        from .workspace_estimates import TTS, family_of, step_up

        family = family_of(self._model, TTS)
        text = params.get("text")
        if family is None or not isinstance(text, str):
            return 0
        return step_up(TTS[family], len(text))

    @tracks_active
    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        temperature: float | None = None,
        instruct: str | None = None,
        cancel_event=None,
        **kwargs,
    ) -> bytes:
        """Synthesize speech from text, returns WAV bytes. ``cancel_event`` (set on a client disconnect)
        or cancelling the awaiting task stops the generation before the next audio chunk.

        Args:
            text: Text to synthesize
            voice: Voice name or speaker identifier
            speed: Speech speed multiplier
            temperature: Sampling temperature
            instruct: Voice description for VoiceDesign models
                (e.g., "A cheerful young female voice with high pitch")
        """
        if self._model is None:
            raise RuntimeError("Engine not started")

        import inspect

        model = self._model
        voice = self._resolve_voice(voice)
        gen_kwargs: dict[str, Any] = {"text": text, "verbose": False}

        # Route parameters based on model's generate() signature
        gen_params = inspect.signature(model.generate).parameters
        has_instruct_param = "instruct" in gen_params
        traits = _traits(model)

        if (
            not traits.named_voices
            and voice
            and voice.lower() != "alloy"
            and not kwargs.get("ref_audio")
        ):
            raise ValueError(
                "This model has no named voice packs; provide reference audio and ref_text"
            )

        if voice is not None and traits.named_voices:
            if "voice" in gen_params:
                gen_kwargs["voice"] = voice
            elif has_instruct_param:
                gen_kwargs["instruct"] = voice
        if instruct is not None and has_instruct_param:
            gen_kwargs["instruct"] = instruct
        elif (
            has_instruct_param
            and "instruct" not in gen_kwargs
            and traits.instruct
            and traits.default_instruct
        ):
            # VoiceDesign models require instruct — provide sensible default
            gen_kwargs["instruct"] = "A clear, natural-sounding voice"
        if speed != 1.0 and "speed" in gen_params and traits.native_speed:
            gen_kwargs["speed"] = speed
        if temperature is not None and "temperature" in gen_params:
            gen_kwargs["temperature"] = temperature
        _max_tokens = _tts_default_max_tokens(
            getattr(self, "_model_path", ""), gen_params, text
        )
        if _max_tokens is not None and not traits.own_token_limit:
            gen_kwargs["max_tokens"] = _max_tokens
        self.check_options(temperature=temperature, **kwargs)
        gen_kwargs.update({k: v for k, v in kwargs.items() if v is not None})
        set_language(gen_kwargs, gen_params, voice, text)
        await self.prepare_language(
            text, voice, kwargs.get("language"), gen_kwargs.get("lang_code")
        )

        # Seed: the API advertises `seed` for reproducibility, but most TTS models'
        # generate() has no seed param and silently swallow it via **kwargs → output was
        # NOT reproducible. A seeded job draws from a random state of its own (OwnDraws);
        # the seed is passed through only if the model genuinely accepts it.
        _seed = gen_kwargs.pop("seed", None)
        if _seed is not None and "seed" in gen_params:
            gen_kwargs["seed"] = _seed
        _draws = OwnDraws(_seed)

        if _traits(model).plain_needs_stream:
            gen_kwargs["stream"] = True
        # Materialize base64 ref_audio (voice cloning) into a temp WAV path
        # since mlx_audio.utils.load_audio only accepts filesystem paths.
        _ref_tmp: str | None = None
        if "ref_audio" in gen_kwargs and gen_kwargs["ref_audio"]:
            resolved, _ref_tmp = materialize_ref_audio(gen_kwargs["ref_audio"])
            gen_kwargs["ref_audio"] = resolved

        from . import settings as _settings

        _sliced = float(_settings.get("YUNSHU_AUX_SLICE_MS") or 0.0) > 0

        def _synthesize_steps(cancel_flag):
            """The synthesis as a generator: one yield per audio chunk the model produces (a sentence for Kokoro), so
            ``run_stepped`` can run a decode round of the main LLM between two chunks. Returns the WAV bytes."""
            if cancel_flag.is_set():  # cancelled while queued: never start the model
                raise asyncio.CancelledError("speech synthesis cancelled")
            from . import tts_steps

            _reset_codec(model)
            if _sliced and tts_steps.supported(model, gen_kwargs):
                # Qwen3-TTS: the talker loop yields every slice of codec frames, the vocoder decode is a step of its own
                results = _draws.steps(
                    tts_steps.qwen3_tts_steps,
                    model,
                    slice_s=float(_settings.get("YUNSHU_AUX_SLICE_MS")) / 1000.0,
                    **gen_kwargs,
                )
            else:
                results = _draws.steps(model.generate, **gen_kwargs)
            sample_rate = getattr(model, "sample_rate", DEFAULT_SAMPLE_RATE)
            audio_chunks = []
            cut = False
            with _stops_between_frames(model, cancel_flag):
                for result in results:
                    if cancel_flag.is_set():
                        raise asyncio.CancelledError("speech synthesis cancelled")
                    if result is not None:
                        audio_chunks.append(np.array(result.audio))
                        cut = cut or _hit_limit(result, gen_kwargs.get("max_tokens"))
                    yield
            if not audio_chunks:
                raise RuntimeError("TTS model produced no audio output")
            audio = np.concatenate(audio_chunks, axis=0)
            # OpenAI guarantees `speed`. When the model has no native speed control
            # (so it wasn't forwarded to generate), resample the output to change the
            # playback rate (speed>1 → fewer samples = faster) instead of ignoring it.
            if speed != 1.0 and "speed" not in gen_kwargs:
                audio = _resample_for_speed(audio, speed)
            wav = SpeechWav(audio_to_wav_bytes(audio, int(sample_rate)))
            wav.cut = cut
            return wav

        def _synthesize_sync(cancel_flag) -> bytes:
            gen = _synthesize_steps(cancel_flag)
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                return stop.value

        from .engine_work import run_stepped

        t0 = time.monotonic()
        try:
            await _read_reference(model, gen_kwargs)
            async with self._one_at_a_time():
                if _sliced:
                    # one engine task per chunk: decode rounds of the main LLM run between chunks
                    # set by the client's leaving, also while a step runs: run_stepped looks between steps only
                    _flag = _Left(cancel_event)
                    try:
                        result = await run_stepped(
                            self,
                            lambda: _synthesize_steps(_flag),
                            cancel_event=cancel_event,
                        )
                    except asyncio.CancelledError:
                        _flag.set()
                        raise
                else:
                    result = await self._run_cancellable(
                        lambda flag: lambda: _synthesize_sync(flag), cancel_event
                    )
        finally:
            if _ref_tmp is not None:
                with contextlib.suppress(OSError):
                    _os.unlink(_ref_tmp)
        elapsed = time.monotonic() - t0
        with self._stats_lock:
            self._synth_count += 1
            self._total_synth_ms += elapsed * 1000.0
        return result

    @tracks_active_gen
    async def synthesize_stream(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        temperature: float | None = None,
        instruct: str | None = None,
        cancel_event: asyncio.Event | None = None,
        **kwargs,
    ):
        """Streaming TTS synthesis — yields audio chunks as they're produced.

        Each yielded chunk is a dict with:
        - "audio": WAV bytes for this chunk
        - "text": Text segment that was synthesized
        - "is_final": True for the last chunk

        Args:
            cancel_event: Optional asyncio.Event — when set, aborts the TTS
                generation loop mid-stream.
        """
        if self._model is None:
            raise RuntimeError("Engine not started")

        import inspect

        model = self._model
        voice = self._resolve_voice(voice)
        gen_kwargs: dict[str, Any] = {"text": text, "verbose": False}

        gen_params = inspect.signature(model.generate).parameters
        has_instruct_param = "instruct" in gen_params
        traits = _traits(model)

        if (
            not traits.named_voices
            and voice
            and voice.lower() != "alloy"
            and not kwargs.get("ref_audio")
        ):
            raise ValueError(
                "This model has no named voice packs; provide reference audio and ref_text"
            )

        if voice is not None and traits.named_voices:
            if "voice" in gen_params:
                gen_kwargs["voice"] = voice
            elif has_instruct_param:
                gen_kwargs["instruct"] = voice
        if instruct is not None and has_instruct_param:
            gen_kwargs["instruct"] = instruct
        elif (
            has_instruct_param
            and "instruct" not in gen_kwargs
            and traits.instruct
            and traits.default_instruct
        ):
            gen_kwargs["instruct"] = "A clear, natural-sounding voice"
        if speed != 1.0 and "speed" in gen_params and traits.native_speed:
            gen_kwargs["speed"] = speed
        if temperature is not None and "temperature" in gen_params:
            gen_kwargs["temperature"] = temperature
        _max_tokens = _tts_default_max_tokens(
            getattr(self, "_model_path", ""), gen_params, text
        )
        if _max_tokens is not None and not traits.own_token_limit:
            gen_kwargs["max_tokens"] = _max_tokens
        self.check_options(temperature=temperature, **kwargs)
        gen_kwargs.update({k: v for k, v in kwargs.items() if v is not None})
        set_language(gen_kwargs, gen_params, voice, text)
        await self.prepare_language(
            text, voice, kwargs.get("language"), gen_kwargs.get("lang_code")
        )
        # a speed the model does not apply is resampled here, which only a whole segment survives: chunk by
        # chunk it bends every border
        if traits.streams_by_interval and (speed == 1.0 or "speed" in gen_kwargs):
            from . import settings

            interval = float(settings.get("YUNSHU_TTS_STREAM_INTERVAL"))
            if interval > 0:
                gen_kwargs.setdefault("stream", True)
                gen_kwargs.setdefault("streaming_interval", max(interval, 0.08))
        if traits.first_sentence_apart:
            gen_kwargs["text"] = first_sentence_apart(gen_kwargs["text"])

        # Seed: the API advertises `seed` for reproducibility, but most TTS models'
        # generate() has no seed param and silently swallow it via **kwargs → output was
        # NOT reproducible. A seeded job draws from a random state of its own (OwnDraws);
        # the seed is passed through only if the model genuinely accepts it.
        _seed = gen_kwargs.pop("seed", None)
        if _seed is not None and "seed" in gen_params:
            gen_kwargs["seed"] = _seed
        _draws = OwnDraws(_seed)

        # Materialize base64 ref_audio (voice cloning) into a temp WAV path.
        _ref_tmp: str | None = None
        if "ref_audio" in gen_kwargs and gen_kwargs["ref_audio"]:
            resolved, _ref_tmp = materialize_ref_audio(gen_kwargs["ref_audio"])
            gen_kwargs["ref_audio"] = resolved

        sample_rate = getattr(model, "sample_rate", DEFAULT_SAMPLE_RATE)
        # One chunk per executor task: the GPU thread never waits for the client. Between chunks
        # it is free for every other model, and a client that stops reading only stops the next
        # task from being submitted (backpressure lives on the event loop, not on the GPU thread).
        _cancel = threading.Event()
        if cancel_event is not None and cancel_event.is_set():
            _cancel.set()

        def _cancelled() -> bool:
            return _cancel.is_set() or (
                cancel_event is not None and cancel_event.is_set()
            )

        _state: dict[str, Any] = {"iter": None}

        def _next_chunk():
            """Runs on the MLX thread: the next chunk as (pcm bytes, text), or None at the end."""
            if _cancelled():
                return None
            if _state["iter"] is None:
                _reset_codec(model)
                _state["iter"] = _draws.steps(_generator_of(model), **gen_kwargs)
            result = next(_state["iter"], None)
            if result is None:
                return None
            if _hit_limit(result, gen_kwargs.get("max_tokens")):
                _state["cut"] = True
            audio = np.array(result.audio).flatten()
            # a stream may end on an empty chunk (Orpheus, CSM): nothing to resample
            if speed != 1.0 and "speed" not in gen_kwargs and audio.size:
                audio = _resample_for_speed(audio, speed)
            # NaN/Inf guard (np.clip passes NaN through and (NaN*32767).astype(int16) is a
            # garbage sample + a RuntimeWarning mid-stream). Mirrors audio_to_wav_bytes.
            audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
            audio = np.clip(audio, -1.0, 1.0)
            return (audio * 32767).astype(np.int16).tobytes(), getattr(
                result, "text", ""
            )

        loop = asyncio.get_running_loop()
        stream_t0 = time.monotonic()
        try:
            await _read_reference(model, gen_kwargs)
            _produced = False

            async def _made():
                first_chunk = True
                async with self._one_at_a_time(bool(gen_kwargs.get("stream"))):
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            _cancel.set()
                        if _cancelled():
                            logger.info("TTS stream cancelled mid-generation")
                            break
                        step = await loop.run_in_executor(self._executor, _next_chunk)
                        if step is None:
                            break
                        raw_bytes, seg_text = step
                        if first_chunk:
                            # WAV header with data_size=0 signals unknown length: clients read until the
                            # stream ends (no fabricated size that could overflow the 32-bit RIFF field).
                            wav_header = make_wav_header(
                                data_size=0,
                                sample_rate=int(sample_rate),
                                num_channels=1,
                                streaming=True,
                            )
                            raw_bytes = wav_header + raw_bytes
                            first_chunk = False
                        yield {"audio": raw_bytes, "text": seg_text, "is_final": False}

            made = _made()
            if traits.codec_keeps_state or (
                traits.stream_keeps_state and gen_kwargs.get("stream")
            ):
                made = _read_ahead(made)
            async with contextlib.aclosing(made) as chunks:
                async for chunk in chunks:
                    if _cancelled():
                        break  # what was read ahead is not wanted either
                    _produced = True
                    yield chunk
            if not _produced and not _cancelled():
                # synthesize() raises here: a stream must not end "successfully" with no audio at all
                raise RuntimeError("TTS model produced no audio output")
            yield {
                "audio": b"",
                "text": "",
                "is_final": True,
                "cut": bool(_state.get("cut")),
            }
        except Exception as e:
            logger.error(f"TTS stream error: {e}", exc_info=True)
            # An ERROR-tagged terminal chunk (is_final=True), not a bare end: the route surfaces
            # a proper error event + [DONE] instead of a truncated stream that looks like a short
            # clip. The realtime consumer treats empty audio + is_final as a clean turn end.
            last = {"audio": b"", "text": "", "error": str(e), "is_final": True}
            if isinstance(e, ImportError):  # a retry cannot help: the caller is told
                last["missing_package"] = str(e)
            yield last
        finally:
            _cancel.set()
            stream_elapsed = time.monotonic() - stream_t0
            with self._stats_lock:
                self._stream_count += 1
                self._total_stream_ms += stream_elapsed * 1000.0
            if _ref_tmp is not None:
                with contextlib.suppress(OSError):
                    _os.unlink(_ref_tmp)

    async def prepare_language(
        self,
        text: str,
        voice: str | None,
        language: str | None,
        code: str | None = None,
    ) -> None:
        """Prepare language data before dispatching synthesis to the MLX executor."""
        if not type(self._model).__module__.startswith("mlx_audio.tts.models.kokoro"):
            return
        code = code or self.text_language(text, voice, language) or "a"
        if code in ("a", "b"):
            from .kokoro_spacy import ensure_english_model

            await asyncio.to_thread(ensure_english_model)
        elif code == "j":
            from .kokoro_ja import ensure_japanese_reader

            ensure_japanese_reader()

    def text_language(
        self,
        text: str,
        voice: str | None,
        language: str | None,
        context: str = "",
    ) -> str | None:
        """The ``lang_code`` for a whole text that is then spoken in several calls, so it does not change between them.
        ``context``: what the same reply said before ``text`` (a reply spoken sentence by sentence as it is written);
        pass the result on as ``lang_code``."""
        import inspect

        model: Any = self._model  # mlx-audio supplies model-specific implementations.
        param = inspect.signature(model.generate).parameters.get("lang_code")
        if param is None:
            return None
        return lang_code(
            param.default, self._resolve_voice(voice), text, language, context
        )

    def list_voices(self) -> list[str]:
        """Return voices available on this TTS model.

        Checks the loaded model for a ``voices`` attribute.  If the model
        does not expose one, falls back to the module-level DEFAULT_VOICES.
        """
        if self._model is not None:
            model_voices = getattr(self._model, "voices", None)
            if isinstance(model_voices, (list, tuple)) and model_voices:
                return list(model_voices)
        named = named_voices(self._model_path) if self._model_path else None
        if named is not None:
            return named  # empty for a model whose speaker is sampled or cloned
        return self._speakers() or self._voice_packs() or list(DEFAULT_VOICES)

    def get_stats(self) -> dict:
        with self._stats_lock:
            synth_count = self._synth_count
            stream_count = self._stream_count
            total_synth_ms = self._total_synth_ms
            total_stream_ms = self._total_stream_ms
        return {
            "model": self._model_path,
            "loaded": self.is_loaded,
            "running": self._running,
            "synth_count": synth_count,
            "stream_count": stream_count,
            "total_synth_ms": round(total_synth_ms, 1),
            "total_stream_ms": round(total_stream_ms, 1),
            "avg_synth_ms": round(total_synth_ms / synth_count, 1)
            if synth_count > 0
            else 0.0,
            "avg_stream_ms": round(total_stream_ms / stream_count, 1)
            if stream_count > 0
            else 0.0,
        }
