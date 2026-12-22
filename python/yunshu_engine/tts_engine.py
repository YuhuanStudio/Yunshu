"""MLX-native text-to-speech engine (mlx-audio)."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
import os as _os
import re
import threading
import time
from collections.abc import Iterable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

from .active_tracking import tracks_active, tracks_active_gen
from .audio_wav import (
    DEFAULT_SAMPLE_RATE,
    audio_to_wav_bytes,
    make_wav_header,
    materialize_ref_audio,
)
from .modality_engine import ModalityEngine
from .types import EngineConfig

# Qwen3-TTS decodes at most this many codec frames per segment. mlx-audio <= 0.5 defaults
# to it; 0.6+ defaults ``max_tokens=None`` -> the checkpoint's generation_config.json, else
# 2048, which truncates long speech. Passed explicitly whenever the model leaves it open.
TTS_DEFAULT_MAX_TOKENS = 4096


def _tts_default_max_tokens(model_path: str, gen_params) -> int | None:
    """The ``max_tokens`` to pass to a TTS ``generate()``, or None to pass nothing.

    Only a model whose ``max_tokens`` default is None is touched (the upstream default
    would then be 2048 or the checkpoint's own setting): an int default is already the
    effective value, and other TTS models keep their own limits. A checkpoint that sets
    ``max_new_tokens`` / ``max_tokens`` in generation_config.json keeps it (upstream reads
    it when None)."""
    param = gen_params.get("max_tokens")
    if param is None or param.default is not None:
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
    return TTS_DEFAULT_MAX_TOKENS


# ── Voice catalogue ───────────────────────────────────────────────────────────

# Built-in voice names for VoiceDesign-style models.  When mlx-audio or a
# loaded TTS model exposes its own voice list we return that instead.
DEFAULT_VOICES: list[str] = ["alloy", "chelsie", "ethan", "aiden"]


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


_LANGUAGE_NAMES = {
    "en": "english",
    "zh": "chinese",
    "ja": "japanese",
    "ko": "korean",
    "de": "german",
    "fr": "french",
    "es": "spanish",
    "it": "italian",
    "pt": "portuguese",
    "ru": "russian",
}
# Kokoro's one-letter pipelines; the first letter of a voice pack name is its language
_KOKORO_CODES = {
    "a": ("en", "en-us", "english", "american english"),
    "b": ("en-gb", "british english"),
    "e": ("es", "spanish"),
    "f": ("fr", "fr-fr", "french"),
    "h": ("hi", "hindi"),
    "i": ("it", "italian"),
    "j": ("ja", "japanese"),
    "p": ("pt", "pt-br", "portuguese"),
    "z": ("zh", "zh-cn", "zh-tw", "chinese", "mandarin chinese"),
}
_KOKORO_VOICE = re.compile(r"^([abefhijpz])[fm]_")


def _kokoro_code(language: str | None, voice: str | None) -> str | None:
    if language:
        key = language.strip().lower().replace("_", "-")
        for code, names in _KOKORO_CODES.items():
            if key == code or key in names:
                return code
        raise ValueError(
            f"Kokoro does not speak {language!r}; use one of "
            + ", ".join(names[0] for names in _KOKORO_CODES.values())
        )
    m = _KOKORO_VOICE.match(voice or "")
    return m.group(1) if m else None


def _route_language(model: Any, gen_params: Any, gen_kwargs: dict) -> None:
    """The API's ``language`` as the model's own ``lang_code``: mlx-audio takes ``language`` into ``**kwargs`` and
    ignores it, so Kokoro read every voice with American English phonemes. Unset, Kokoro's comes from the voice."""
    if "lang_code" not in gen_params:
        return
    language = gen_kwargs.pop("language", None)
    family = type(model).__module__.lower()
    if "kokoro" in family:
        code = _kokoro_code(language, gen_kwargs.get("voice"))
        if code in ("j", "z"):  # their phonemizers are optional packages
            name = "misaki.ja" if code == "j" else "misaki.zh"
            try:
                importlib.import_module(name)
            except ImportError as exc:
                raise ValueError(
                    f"this voice needs the {name} phonemizer, which is not installed ({exc})"
                ) from None
    elif language and "qwen3_tts" in family:
        key = language.strip().lower()
        code = _LANGUAGE_NAMES.get(key.split("-")[0], key)
    else:
        code = language
    if code:
        gen_kwargs["lang_code"] = code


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
                "mlx-audio is required for TTS. Install with: pip install mlx-audio"
            ) from e

        from .audio_patches import install_tts

        install_tts()  # mlx-audio fixes after the 0.5.9 pin (Kokoro local voices)

        # Extra checkpoint tensors may be ignored; a model parameter without one fails the load
        # (a blanket strict=False retry would serve it randomly initialised).
        from .checkpoint_keys import lenient_extras_load

        with lenient_extras_load():
            self._model = load_model(self._model_path, strict=True)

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
        if getattr(config, "model_type", None) == "fish_drama3" and not ref_text:
            return "Drama-3 requires ref_text for each reference recording"
        if getattr(config, "model_type", None) == "qwen3_tts":
            if getattr(config, "tts_model_type", "base") != "base":
                return "Qwen3-TTS CustomVoice/VoiceDesign ignore reference cloning; choose a Base model"
            if not ref_text:
                return "Qwen3-TTS Base requires ref_text; provide the sample transcript at enrollment or in the speech request"
        return None

    def _resolve_voice(self, voice: str | None) -> str | None:
        """A model with local voice packs (Kokoro) takes a pack name: an OpenAI name maps to its pack and an unknown
        name is the caller's error (400), not a missing-file 500 from the pipeline."""
        root = getattr(self, "_model_path", "") or ""
        packs = _os.path.join(root, "voices")
        if not voice or not root or "," in voice or not _os.path.isdir(packs):
            return voice
        have = {
            f[: -len(".safetensors")]
            for f in _os.listdir(packs)
            if f.endswith(".safetensors")
        }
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
        is_drama = (
            getattr(getattr(model, "config", None), "model_type", None) == "fish_drama3"
        )

        if (
            is_drama
            and voice
            and voice.lower() != "alloy"
            and not kwargs.get("ref_audio")
        ):
            raise ValueError(
                "Drama-3 has no named voice packs; provide reference audio and ref_text"
            )

        if voice is not None and not is_drama:
            if "voice" in gen_params:
                gen_kwargs["voice"] = voice
            elif has_instruct_param:
                gen_kwargs["instruct"] = voice
        if instruct is not None and has_instruct_param:
            gen_kwargs["instruct"] = instruct
        elif has_instruct_param and "instruct" not in gen_kwargs and not is_drama:
            # VoiceDesign models require instruct — provide sensible default
            gen_kwargs["instruct"] = "A clear, natural-sounding voice"
        if speed != 1.0 and "speed" in gen_params and not is_drama:
            gen_kwargs["speed"] = speed
        if temperature is not None and "temperature" in gen_params:
            gen_kwargs["temperature"] = temperature
        _max_tokens = _tts_default_max_tokens(
            getattr(self, "_model_path", ""), gen_params
        )
        if _max_tokens is not None and not is_drama:
            gen_kwargs["max_tokens"] = _max_tokens
        gen_kwargs.update(kwargs)
        _route_language(model, gen_params, gen_kwargs)

        # Seed: the API advertises `seed` for reproducibility, but most TTS models'
        # generate() has no seed param and silently swallow it via **kwargs → output was
        # NOT reproducible. Apply it as the global mx seed before generation (and pass it
        # through only if the model genuinely accepts it).
        _seed = gen_kwargs.pop("seed", None)
        if _seed is not None and "seed" in gen_params:
            gen_kwargs["seed"] = _seed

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
            if _seed is not None:
                import mlx.core as _mx

                _mx.random.seed(int(_seed))
            from . import tts_steps

            if _sliced and tts_steps.supported(model, gen_kwargs):
                # Qwen3-TTS: the talker loop yields every slice of codec frames, the vocoder decode is a step of its own
                results = tts_steps.qwen3_tts_steps(
                    model,
                    slice_s=float(_settings.get("YUNSHU_AUX_SLICE_MS")) / 1000.0,
                    **gen_kwargs,
                )
            else:
                results = model.generate(**gen_kwargs)
            sample_rate = getattr(model, "sample_rate", DEFAULT_SAMPLE_RATE)
            audio_chunks = []
            for result in results:
                if cancel_flag.is_set():
                    raise asyncio.CancelledError("speech synthesis cancelled")
                if result is not None:
                    audio_chunks.append(np.array(result.audio))
                yield
            if not audio_chunks:
                raise RuntimeError("TTS model produced no audio output")
            audio = np.concatenate(audio_chunks, axis=0)
            # OpenAI guarantees `speed`. When the model has no native speed control
            # (so it wasn't forwarded to generate), resample the output to change the
            # playback rate (speed>1 → fewer samples = faster) instead of ignoring it.
            if speed != 1.0 and "speed" not in gen_kwargs:
                audio = _resample_for_speed(audio, speed)
            return audio_to_wav_bytes(audio, int(sample_rate))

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
            if _sliced:
                # one engine task per chunk: decode rounds of the main LLM run between chunks
                _flag = threading.Event()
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
        is_drama = (
            getattr(getattr(model, "config", None), "model_type", None) == "fish_drama3"
        )

        if (
            is_drama
            and voice
            and voice.lower() != "alloy"
            and not kwargs.get("ref_audio")
        ):
            raise ValueError(
                "Drama-3 has no named voice packs; provide reference audio and ref_text"
            )

        if voice is not None and not is_drama:
            if "voice" in gen_params:
                gen_kwargs["voice"] = voice
            elif has_instruct_param:
                gen_kwargs["instruct"] = voice
        if instruct is not None and has_instruct_param:
            gen_kwargs["instruct"] = instruct
        elif has_instruct_param and "instruct" not in gen_kwargs and not is_drama:
            gen_kwargs["instruct"] = "A clear, natural-sounding voice"
        if speed != 1.0 and "speed" in gen_params and not is_drama:
            gen_kwargs["speed"] = speed
        if temperature is not None and "temperature" in gen_params:
            gen_kwargs["temperature"] = temperature
        _max_tokens = _tts_default_max_tokens(
            getattr(self, "_model_path", ""), gen_params
        )
        if _max_tokens is not None and not is_drama:
            gen_kwargs["max_tokens"] = _max_tokens
        gen_kwargs.update(kwargs)
        _route_language(model, gen_params, gen_kwargs)
        if is_drama:
            gen_kwargs["stream"] = True

        # Seed: the API advertises `seed` for reproducibility, but most TTS models'
        # generate() has no seed param and silently swallow it via **kwargs → output was
        # NOT reproducible. Apply it as the global mx seed before generation (and pass it
        # through only if the model genuinely accepts it).
        _seed = gen_kwargs.pop("seed", None)
        if _seed is not None and "seed" in gen_params:
            gen_kwargs["seed"] = _seed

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
                if _seed is not None:
                    import mlx.core as _mx

                    _mx.random.seed(int(_seed))
                gen_fn = (
                    model.stream_generate
                    if hasattr(model, "stream_generate")
                    and callable(model.stream_generate)
                    else model.generate
                )
                _state["iter"] = iter(gen_fn(**gen_kwargs))
            result = next(_state["iter"], None)
            if result is None:
                return None
            audio = np.array(result.audio).flatten()
            if speed != 1.0 and "speed" not in gen_kwargs:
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
            _first_chunk = True
            _produced = False
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _cancel.set()
                if _cancelled():
                    logger.info("TTS stream cancelled mid-generation")
                    break
                step = await loop.run_in_executor(self._executor, _next_chunk)
                if step is None:
                    break
                _produced = True
                raw_bytes, seg_text = step
                if _first_chunk:
                    # WAV header with data_size=0 signals unknown length: clients read until the
                    # stream ends (no fabricated size that could overflow the 32-bit RIFF field).
                    wav_header = make_wav_header(
                        data_size=0,
                        sample_rate=int(sample_rate),
                        num_channels=1,
                        streaming=True,
                    )
                    raw_bytes = wav_header + raw_bytes
                    _first_chunk = False
                yield {"audio": raw_bytes, "text": seg_text, "is_final": False}
            if not _produced and not _cancelled():
                # synthesize() raises here: a stream must not end "successfully" with no audio at all
                raise RuntimeError("TTS model produced no audio output")
            yield {"audio": b"", "text": "", "is_final": True}
        except Exception as e:
            logger.error(f"TTS stream error: {e}", exc_info=True)
            # An ERROR-tagged terminal chunk (is_final=True), not a bare end: the route surfaces
            # a proper error event + [DONE] instead of a truncated stream that looks like a short
            # clip. The realtime consumer treats empty audio + is_final as a clean turn end.
            yield {"audio": b"", "text": "", "error": str(e), "is_final": True}
        finally:
            _cancel.set()
            stream_elapsed = time.monotonic() - stream_t0
            with self._stats_lock:
                self._stream_count += 1
                self._total_stream_ms += stream_elapsed * 1000.0
            if _ref_tmp is not None:
                with contextlib.suppress(OSError):
                    _os.unlink(_ref_tmp)

    def list_voices(self) -> list[str]:
        """Return voices available on this TTS model.

        Checks the loaded model for a ``voices`` attribute.  If the model
        does not expose one, falls back to the module-level DEFAULT_VOICES.
        """
        if self._model is not None:
            model_voices = getattr(self._model, "voices", None)
            if isinstance(model_voices, (list, tuple)) and model_voices:
                return list(model_voices)
        return list(DEFAULT_VOICES)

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
