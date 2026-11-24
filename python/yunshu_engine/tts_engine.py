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

# Longest the shared MLX thread waits on a TTS client that stopped reading.
_CLIENT_STALL_S = 1.0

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


class TTSEngine(ModalityEngine):
    """MLX-native Text-to-Speech engine using mlx-audio.

    Architecture:
    - Lazy import of mlx_audio (avoids import errors if not installed)
    - All GPU work on shared MLX executor (prevents Metal stream conflicts)
    - model.generate() returns iterable of audio results
    """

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

    @tracks_active
    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        temperature: float | None = None,
        instruct: str | None = None,
        **kwargs,
    ) -> bytes:
        """Synthesize speech from text, returns WAV bytes.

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

        if voice is not None:
            if "voice" in gen_params:
                gen_kwargs["voice"] = voice
            elif has_instruct_param:
                gen_kwargs["instruct"] = voice
        if instruct is not None and has_instruct_param:
            gen_kwargs["instruct"] = instruct
        elif has_instruct_param and "instruct" not in gen_kwargs:
            # VoiceDesign models require instruct — provide sensible default
            gen_kwargs["instruct"] = "A clear, natural-sounding voice"
        if speed != 1.0 and "speed" in gen_params:
            gen_kwargs["speed"] = speed
        if temperature is not None and "temperature" in gen_params:
            gen_kwargs["temperature"] = temperature
        _max_tokens = _tts_default_max_tokens(
            getattr(self, "_model_path", ""), gen_params
        )
        if _max_tokens is not None:
            gen_kwargs["max_tokens"] = _max_tokens
        gen_kwargs.update(kwargs)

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

        def _synthesize_sync() -> bytes:
            if _seed is not None:
                import mlx.core as _mx

                _mx.random.seed(int(_seed))
            results = model.generate(**gen_kwargs)
            sample_rate = getattr(model, "sample_rate", DEFAULT_SAMPLE_RATE)
            audio_chunks = []
            for result in results:
                audio_chunks.append(np.array(result.audio))
            if not audio_chunks:
                raise RuntimeError("TTS model produced no audio output")
            audio = np.concatenate(audio_chunks, axis=0)
            # OpenAI guarantees `speed`. When the model has no native speed control
            # (so it wasn't forwarded to generate), resample the output to change the
            # playback rate (speed>1 → fewer samples = faster) instead of ignoring it.
            if speed != 1.0 and "speed" not in gen_kwargs:
                audio = _resample_for_speed(audio, speed)
            return audio_to_wav_bytes(audio, int(sample_rate))

        t0 = time.monotonic()
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(self._executor, _synthesize_sync)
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

        if voice is not None:
            if "voice" in gen_params:
                gen_kwargs["voice"] = voice
            elif has_instruct_param:
                gen_kwargs["instruct"] = voice
        if instruct is not None and has_instruct_param:
            gen_kwargs["instruct"] = instruct
        elif has_instruct_param and "instruct" not in gen_kwargs:
            gen_kwargs["instruct"] = "A clear, natural-sounding voice"
        if speed != 1.0 and "speed" in gen_params:
            gen_kwargs["speed"] = speed
        if temperature is not None and "temperature" in gen_params:
            gen_kwargs["temperature"] = temperature
        _max_tokens = _tts_default_max_tokens(
            getattr(self, "_model_path", ""), gen_params
        )
        if _max_tokens is not None:
            gen_kwargs["max_tokens"] = _max_tokens
        gen_kwargs.update(kwargs)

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

        import queue as _queue_mod

        _thread_queue: _queue_mod.Queue[dict | None] = _queue_mod.Queue(maxsize=64)
        sample_rate = getattr(model, "sample_rate", DEFAULT_SAMPLE_RATE)
        # Thread-safe cancel flag — asyncio.Event.is_set() reads a bool but
        # calling it from the executor thread is technically unsafe in older
        # Python.  Mirror the state into a threading.Event for safe cross-thread
        # access.
        _cancel = threading.Event()
        if cancel_event is not None and cancel_event.is_set():
            _cancel.set()

        def _cancelled() -> bool:
            # The caller's event is read directly (a plain bool) so a barge-in stops
            # the thread at its next chunk even while the consumer is not reading.
            return _cancel.is_set() or (
                cancel_event is not None and cancel_event.is_set()
            )

        def _put_terminal(item):
            # Never drop queued audio to make room for the terminal marker: wait
            # for the consumer (bounded by the stalled-client deadline).
            _deadline = time.monotonic() + _CLIENT_STALL_S
            while time.monotonic() < _deadline:
                try:
                    _thread_queue.put(item, timeout=0.05)
                    return
                except _queue_mod.Full:
                    if _cancelled():
                        return

        def _stream_sync():
            try:
                if _seed is not None:
                    import mlx.core as _mx

                    _mx.random.seed(int(_seed))
                gen_fn = (
                    model.stream_generate
                    if hasattr(model, "stream_generate")
                    and callable(model.stream_generate)
                    else model.generate
                )
                _first_chunk = True
                _produced = False
                # cancelled while queued behind other work: never start the model
                gen_iter = iter(()) if _cancelled() else iter(gen_fn(**gen_kwargs))
                while True:
                    # Cooperative cancel BEFORE paying for the next chunk.
                    if _cancelled():
                        logger.info("TTS stream cancelled mid-generation")
                        break
                    result = next(gen_iter, None)
                    if result is None:
                        break
                    _produced = True
                    audio = np.array(result.audio).flatten()
                    if speed != 1.0 and "speed" not in gen_kwargs:
                        audio = _resample_for_speed(audio, speed)
                    # Propagate the NaN/Inf guard to the streaming
                    # encoder — this third encode site was missed (np.clip passes NaN
                    # through and (NaN*32767).astype(int16) is a garbage sample + a
                    # RuntimeWarning mid-stream). Mirrors audio_to_wav_bytes.
                    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
                    audio = np.clip(audio, -1.0, 1.0)
                    pcm = (audio * 32767).astype(np.int16)
                    raw_bytes = pcm.tobytes()
                    if _first_chunk:
                        # Send a WAV header with data_size=0 to signal
                        # unknown length.  Clients read until the stream
                        # ends.  This avoids a fabricated size that could
                        # be wrong or overflow the 32-bit RIFF field.
                        wav_header = make_wav_header(
                            data_size=0,
                            sample_rate=int(sample_rate),
                            num_channels=1,
                            streaming=True,
                        )
                        _thread_queue.put_nowait(
                            {
                                "audio": wav_header + raw_bytes,
                                "text": getattr(result, "text", ""),
                                "is_final": False,
                            }
                        )
                        _first_chunk = False
                    else:
                        # The executor is shared with every other model: never
                        # wait long on a client that stopped reading.
                        _deadline = time.monotonic() + _CLIENT_STALL_S
                        _item = {
                            "audio": raw_bytes,
                            "text": getattr(result, "text", ""),
                            "is_final": False,
                        }
                        while True:
                            try:
                                _thread_queue.put(_item, timeout=0.05)
                                break
                            except _queue_mod.Full:
                                if _cancelled():
                                    break
                                if time.monotonic() >= _deadline:
                                    logger.warning(
                                        "TTS stream client stalled for %.1fs; "
                                        "aborting stream",
                                        _CLIENT_STALL_S,
                                    )
                                    _cancel.set()
                                    raise RuntimeError(
                                        "TTS stream aborted: client not reading"
                                    ) from None
                if not _produced and not _cancelled():
                    # synthesize() raises here: a stream must not end "successfully" with no audio at all
                    raise RuntimeError("TTS model produced no audio output")
                # Send is_final sentinel — drain one item if full so the client
                # always receives the completion marker and doesn't hang.
                _put_terminal({"audio": b"", "text": "", "is_final": True})
            except Exception as e:
                logger.error(f"TTS stream error: {e}", exc_info=True)
                # Enqueue an ERROR-tagged terminal chunk, NOT a bare None. A bare
                # None tripped synthesize_stream's `if chunk is None: break` drain WITHOUT
                # yielding an is_final marker, so the /v1/audio/speech route never reached its
                # terminal error/done block → a mid-synthesis failure produced a TRUNCATED SSE
                # stream indistinguishable from a successful short clip. The error chunk
                # (is_final=True) is yielded to the consumer, which surfaces a proper error
                # event + [DONE]. The realtime consumer treats empty-audio+is_final as a clean
                # turn end (its finally still emits the terminal audio.done).
                _err = {"audio": b"", "text": "", "error": str(e), "is_final": True}
                _put_terminal(_err)

        loop = asyncio.get_running_loop()
        stream_task = loop.run_in_executor(self._executor, _stream_sync)

        stream_t0 = time.monotonic()
        try:
            while True:
                # Propagate cancel_event to the thread-safe flag so the
                # executor thread can pick it up without touching asyncio.
                if cancel_event is not None and cancel_event.is_set():
                    _cancel.set()
                try:
                    chunk = _thread_queue.get_nowait()
                except _queue_mod.Empty:
                    await asyncio.sleep(0.01)  # Brief yield to event loop
                    continue
                if chunk is None:
                    break
                yield chunk
                if chunk.get("is_final"):
                    break
        finally:
            # Signal the executor thread to stop (in case it hasn't yet)
            _cancel.set()
            stream_elapsed = time.monotonic() - stream_t0
            with self._stats_lock:
                self._stream_count += 1
                self._total_stream_ms += stream_elapsed * 1000.0
            if not stream_task.done():
                stream_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await stream_task
            # Drain remaining queue items to unblock the executor thread
            while True:
                try:
                    _thread_queue.get_nowait()
                except _queue_mod.Empty:
                    break
            # Clean up temp ref_audio file (if any)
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
