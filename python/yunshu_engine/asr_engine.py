"""MLX-native speech-to-text engine (mlx-audio)."""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

from .active_tracking import tracks_active
from .audio_wav import (
    decoded_audio_duration_s,
    wav_audio_duration_s,
    wav_with_true_sizes,
)
from .modality_engine import ModalityEngine
from .types import EngineConfig


def _ensure_whisper_processor(model_path: str) -> None:
    """If `model_path` is a LOCAL Whisper model dir missing the HuggingFace processor,
    fetch it from the matching `openai/whisper-*` repo.

    Some mlx-community Whisper repos ship only ``weights.npz`` + ``config.json`` (no
    tokenizer / feature-extractor), so mlx-audio's ``WhisperProcessor.from_pretrained``
    can't load and ASR fails with "Processor not found". We fetch just the small processor
    files (inferring the base repo by stripping mlx/quant suffixes from the dir name).
    Best-effort + offline-safe: any failure is logged and load proceeds so mlx-audio's own
    error still surfaces if the model is genuinely unusable."""
    import os

    # Only LOCAL dirs — an HF repo id resolves its own processor on download.
    if not os.path.isdir(model_path):
        return
    base = os.path.basename(model_path.rstrip("/"))
    if "whisper" not in base.lower():
        return
    if os.path.exists(os.path.join(model_path, "preprocessor_config.json")):
        return  # processor already present
    repo_name = base
    for suf in ("-mlx", "-bf16", "-fp16", "-4bit", "-8bit", "-q4", "-q8"):
        if repo_name.lower().endswith(suf):
            repo_name = repo_name[: -len(suf)]
    repo = f"openai/{repo_name}"
    try:
        from huggingface_hub import snapshot_download

        logger.info(
            "Whisper processor missing in %s — auto-fetching from %s", model_path, repo
        )
        snapshot_download(
            repo,
            local_dir=model_path,
            allow_patterns=[
                "preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
                "added_tokens.json",
                "normalizer.json",
                "generation_config.json",
            ],
        )
    except Exception as e:
        logger.warning(
            "Could not auto-fetch the Whisper processor from %s (%s); ASR may fail to "
            "load. Place the processor files in %s manually.",
            repo,
            e,
            model_path,
        )


class ASREngine(ModalityEngine):
    """MLX-native Speech-to-Text engine using mlx-audio.

    Architecture:
    - model.generate() for transcription
    - Lazy import of mlx_audio
    - GPU work on shared executor
    """

    modality = "asr"

    def __init__(self, model_path: str, config: EngineConfig | None = None) -> None:
        super().__init__(model_path)
        self._model = None
        # VAD for voice activity detection
        from .vad import create_vad

        self._vad = create_vad()
        # Metrics (protected by _stats_lock for thread safety)
        self._stats_lock = threading.Lock()
        self._transcribe_count = 0
        self._total_transcribe_ms = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load_sync(self) -> None:
        """Load the ASR model (sync, called from executor)."""
        try:
            from mlx_audio.stt.utils import load_model
        except ImportError as e:
            raise ImportError(
                "mlx-audio is required for ASR. Install with: pip install mlx-audio"
            ) from e

        from .audio_patches import install_stt

        install_stt()  # mlx-audio fixes after the 0.5.9 pin (whisper no_speech, Qwen3-ASR language)

        # Whisper repos that ship only weights lack the HF processor → fetch it first.
        _ensure_whisper_processor(self._model_path)
        self._model = load_model(self._model_path)
        logger.info(f"ASR engine loaded: {self._model_path}")

    def _release(self) -> None:
        self._model = None

    def workspace_bytes(self, entry: str, params: dict) -> int:
        """Working set by the seconds of audio (read from the WAV header), for the measured families (Whisper,
        Qwen3-ASR); 0 for another family or an audio file whose length is not in a WAV header."""
        from .workspace_estimates import ASR, family_of, step_up

        family = family_of(self._model, ASR)
        path = params.get("audio_path")
        seconds = wav_audio_duration_s(path) if isinstance(path, str) else None
        if family is None or seconds is None:
            return 0
        return step_up(ASR[family], seconds)

    @tracks_active
    async def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        cancel_event=None,
        **kwargs,
    ) -> dict[str, Any]:
        """Transcribe audio file. Returns {text, language, segments, duration}. ``cancel_event`` (a client
        disconnect) or cancelling the awaiting task drops the transcription while it is still queued
        behind other GPU work (one model call cannot be interrupted once it runs)."""
        if self._model is None:
            raise RuntimeError("Engine not started")

        # A WAV with no samples has nothing to transcribe: an empty transcription, not an
        # upstream "zero samples" error surfacing as a 500.
        if wav_audio_duration_s(audio_path) == 0:
            return {
                "text": "",
                "language": language or "und",
                "segments": [],
                "duration": 0.0,
            }

        # Actual audio duration in seconds from the decoded clip (not inference time); used in the returned dict.
        _audio_duration_s: float | None = None

        # VAD pre-check: skip transcription when no speech is detected. The clip is decoded by the audio library's
        # audio_io (WAV of any bit depth / channel count / streamed header, MP3, FLAC, ...), mono, float32;
        # a file it cannot decode skips the gate and the ASR model reads it itself.
        if self._vad is not None:
            try:
                import numpy as np
                from mlx_audio import audio_io

                with open(audio_path, "rb") as f:
                    raw = wav_with_true_sizes(f.read())
                samples, file_sr = audio_io.read(
                    io.BytesIO(raw), dtype="float32", nchannels=1
                )
                if file_sr and file_sr > 0:
                    _audio_duration_s = len(samples) / file_sr
                vad_sr = self._vad.sample_rate
                if file_sr != vad_sr and file_sr > 0 and len(samples) > 0:
                    from mlx_audio.resample import resample_audio_array

                    samples = resample_audio_array(samples, file_sr, vad_sr)
                if len(samples) > 0:
                    # Reset the VAD's adaptive state per file: the shared EnergyVAD accumulates a noise floor and
                    # latches _is_speaking, so one upload must not colour the next.
                    self._vad.reset()
                    frame_samples = int(
                        self._vad.sample_rate * self._vad.frame_duration_ms / 1000
                    )
                    speech_detected = False
                    offset = 0
                    # The final partial frame (or a clip shorter than one frame) is judged too.
                    while offset < len(samples):
                        frame_data = samples[offset : offset + frame_samples]
                        # EnergyVAD.process_frame expects raw int16 bytes; *32767 (not 32768) keeps +1.0 in range.
                        frame_bytes = (
                            (np.clip(frame_data, -1.0, 1.0) * 32767.0)
                            .astype(np.int16)
                            .tobytes()
                        )
                        vad_result = self._vad.process_frame(
                            frame_bytes, sample_rate=self._vad.sample_rate
                        )
                        if vad_result.is_speech:
                            speech_detected = True
                            break
                        # is_speech latches only after ~3 consecutive loud frames (streaming design); for a one-shot
                        # file gate a single frame above the base threshold suffices, or a short "yes" is dropped.
                        if vad_result.energy > self._vad.threshold:
                            speech_detected = True
                            break
                        offset += frame_samples
                    if not speech_detected:
                        logger.debug("VAD: no speech detected, skipping transcription")
                        return {
                            "text": "",
                            "language": language or "und",
                            "segments": [],
                            "duration": 0.0,
                        }
            except Exception:
                logger.debug(
                    "VAD pre-check failed, continuing with transcription", exc_info=True
                )

        # LID: trust the ASR model's own language detection — pass
        # `language=None` and use `result.language`.
        # If the caller did provide a language, honor it as a hint.
        detected_lang = language

        model = self._model

        def _transcribe_steps(cancel_flag, slice_s: float = 0.0):
            """The transcription as a generator: each yield is a place the MLX thread may be handed back (after the
            audio encoder, after the embeddings, every ``slice_s`` of decoded tokens). Returns the result dict."""
            if cancel_flag.is_set():  # cancelled while queued: never start the model
                raise asyncio.CancelledError("transcription cancelled")
            gen_kwargs = dict(kwargs)
            # A None temperature means "use the model's own default decoding".
            # For Whisper that's its temperature-FALLBACK schedule (a tuple 0.0,0.2,…,1.0
            # that retries on compression/logprob failure); forcing a scalar (the old router
            # default 0.0) disabled that fallback. Drop the key so the model keeps its
            # default; an explicitly-provided value still flows through.
            if gen_kwargs.get("temperature") is None:
                gen_kwargs.pop("temperature", None)
            if detected_lang:
                gen_kwargs.setdefault("language", detected_lang)
            # Map OpenAI-style transcription params to the model's actual arg names.
            # Whisper's biasing hint is `initial_prompt` (not `prompt`), and word-level
            # timestamps require `word_timestamps=True`. Without this mapping a caller's
            # `prompt` / `timestamp_granularities=["word"]` were silently swallowed by the
            # model's **kwargs and had no effect. Non-whisper ASR models ignore the extras.
            _prompt = gen_kwargs.pop("prompt", None)
            if _prompt and "initial_prompt" not in gen_kwargs:
                gen_kwargs["initial_prompt"] = _prompt
            _granularities = gen_kwargs.pop("timestamp_granularities", None)
            if _granularities and "word" in _granularities:
                gen_kwargs.setdefault("word_timestamps", True)
            try:
                from . import asr_steps

                if slice_s > 0 and asr_steps.supported(model, audio_path, gen_kwargs):
                    result = yield from asr_steps.qwen3_asr_steps(
                        asr_steps.inner(model),
                        audio_path,
                        slice_s=slice_s,
                        **asr_steps.step_kwargs(gen_kwargs),
                    )
                else:
                    result = model.generate(audio_path, **gen_kwargs)
            except ValueError:
                # mlx-audio raises on a clip that decodes to zero samples (e.g. an empty
                # mp3/flac): that is an empty transcription, any other ValueError is real.
                if decoded_audio_duration_s(audio_path) == 0:
                    return {
                        "text": "",
                        "language": language or "und",
                        "segments": [],
                        "duration": 0.0,
                    }
                raise

            if hasattr(result, "text"):
                raw_lang = getattr(result, "language", None)
                if isinstance(raw_lang, list):
                    raw_lang = raw_lang[0] if raw_lang else None
                if isinstance(raw_lang, str) and raw_lang.lower() == "none":
                    raw_lang = language

                raw_segs = getattr(result, "segments", None)
                # Parakeet/NeMo return an AlignedResult whose container is
                # `.sentences` (with .start/.end and per-word data on .tokens), NOT
                # `.segments` — so raw_segs was always None and SRT/VTT/verbose_json
                # timestamps came out empty for that whole model family. Synthesize
                # segments from sentences.
                if raw_segs is None and getattr(result, "sentences", None):
                    raw_segs = []
                    for _s in result.sentences:
                        _toks = getattr(_s, "tokens", None) or []
                        raw_segs.append(
                            {
                                "text": getattr(_s, "text", ""),
                                "start": getattr(_s, "start", None),
                                "end": getattr(_s, "end", None),
                                "words": [
                                    {
                                        "word": getattr(_t, "text", ""),
                                        "start": getattr(_t, "start", None),
                                        "end": getattr(_t, "end", None),
                                    }
                                    for _t in _toks
                                ],
                            }
                        )
                segments = []
                if raw_segs:
                    for s in raw_segs:
                        if isinstance(s, dict):
                            seg = dict(s)
                        elif hasattr(s, "__dict__"):
                            seg = vars(s)
                        else:
                            seg = {"text": str(s)}
                        # Normalize timestamp keys to the OpenAI contract
                        # (start/end). mlx-audio ASR models disagree: Whisper emits
                        # start/end, Parakeet/NeMo emit start_time/end_time. Without
                        # this, SRT/VTT subtitle formatters (which read start/end)
                        # collapsed every cue to 00:00:00 for non-Whisper models, and
                        # verbose_json segments carried non-OpenAI keys.
                        if "start" not in seg and "start_time" in seg:
                            seg["start"] = seg["start_time"]
                        if "end" not in seg and "end_time" in seg:
                            seg["end"] = seg["end_time"]
                        segments.append(seg)

                # Resolve language — must always be a string for API contracts.
                # Priority: model result > caller-provided hint > "und" (unknown).
                resolved_lang = raw_lang or language or "und"

                # Duration: prefer ACTUAL audio length over inference wall-clock.
                # Order: WAV-header (from VAD pre-check) → WAV-header here → decode the
                # file (soundfile, covers mp3/flac/ogg) → last segment end timestamp →
                # model.total_time (inference wall-clock — wrong, true last resort only).
                duration = _audio_duration_s
                if duration is None:
                    duration = wav_audio_duration_s(audio_path)
                if duration is None:
                    duration = decoded_audio_duration_s(audio_path)
                if duration is None and segments:
                    # Derive from the last segment's end timestamp if the model emitted one.
                    try:
                        _ends = [
                            float(s.get("end", s.get("end_time", 0.0)))
                            for s in segments
                            if isinstance(s, dict)
                        ]
                        _max_end = max(_ends) if _ends else 0.0
                        if _max_end > 0:
                            duration = _max_end
                    except Exception:
                        pass
                if duration is None:
                    duration = getattr(result, "total_time", 0.0)

                # Surface word-level timestamps. word_timestamps=True is
                # passed to the model when timestamp_granularities=["word"], but the
                # result was never plumbed back, so the verbose_json `words` array
                # (audio.py:773) was always empty — the feature looked wired but was
                # a no-op end to end. Collect from a top-level result.words first,
                # else flatten per-segment word lists. Normalize to {word,start,end}.
                def _norm_word(w):
                    if isinstance(w, dict):
                        d = dict(w)
                    elif hasattr(w, "__dict__"):
                        d = vars(w)
                    else:
                        return None
                    text = d.get("word", d.get("text"))
                    if text is None:
                        return None
                    start = d.get("start", d.get("start_time"))
                    end = d.get("end", d.get("end_time"))
                    out = {"word": text}
                    if start is not None:
                        out["start"] = start
                    if end is not None:
                        out["end"] = end
                    return out

                words = []
                _raw_words = getattr(result, "words", None)
                if _raw_words:
                    words = [w for w in (_norm_word(x) for x in _raw_words) if w]
                else:
                    for seg in segments:
                        for x in seg.get("words") or seg.get("word") or []:
                            nw = _norm_word(x)
                            if nw:
                                words.append(nw)

                out = {
                    "text": result.text or "",
                    "language": resolved_lang,
                    "segments": segments,
                    "duration": duration,
                }
                if words:
                    out["words"] = words
                return out

            return {
                "text": str(result),
                "language": language or "und",
                "segments": [],
                "duration": 0.0,
            }

        def _transcribe_sync(cancel_flag) -> dict:
            gen = _transcribe_steps(cancel_flag)
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                return stop.value

        from . import settings as _settings
        from .engine_work import run_stepped

        t0 = time.monotonic()
        slice_ms = float(_settings.get("YUNSHU_AUX_SLICE_MS") or 0.0)
        from . import asr_steps

        # only a model whose call path is reproduced step by step (Qwen3-ASR) runs as several tasks; every other
        # model (Whisper: its seek loop carries decoder state between windows) stays one cancellable task
        if slice_ms > 0 and asr_steps.supported(model, audio_path, {}):
            # one engine task per step: decode rounds of the main LLM run between two of them
            _flag = threading.Event()
            try:
                result = await run_stepped(
                    self,
                    lambda: _transcribe_steps(_flag, slice_ms / 1000.0),
                    cancel_event=cancel_event,
                )
            except asyncio.CancelledError:
                _flag.set()
                raise
        else:
            result = await self._run_cancellable(
                lambda flag: lambda: _transcribe_sync(flag), cancel_event
            )
        elapsed = time.monotonic() - t0
        with self._stats_lock:
            self._transcribe_count += 1
            self._total_transcribe_ms += elapsed * 1000.0

        # CJK post-processing override: ASR models occasionally misclassify long
        # Chinese audio as English (e.g. Qwen3-ASR on >30s clips). If the output
        # text is dominantly CJK (>30%), override language to "zh". Skip if the
        # caller passed an explicit non-Chinese language hint.
        try:
            text = result.get("text", "") if isinstance(result, dict) else ""
            current_lang = (
                (result.get("language") or "") if isinstance(result, dict) else ""
            )
            caller_hint_is_zh = (language or "").lower().startswith(
                "zh"
            ) or not language
            # Japanese/Korean share Han characters with Chinese; a model that
            # detected them correctly must not be relabeled "zh".
            detected_ja_ko = current_lang.lower().startswith(("ja", "ko"))
            if (
                text
                and caller_hint_is_zh
                and not current_lang.lower().startswith("zh")
                and not detected_ja_ko
            ):
                # Count CJK Unified Ideographs + extensions (excl. punctuation/digits)
                cjk_chars = sum(
                    1
                    for c in text
                    if "一" <= c <= "鿿"  # CJK Unified Ideographs
                    or "㐀" <= c <= "䶿"  # Extension A
                    or "豈" <= c <= "﫿"  # Compatibility Ideographs
                )
                # Denominator: non-whitespace chars (avoids penalising punctuated text)
                non_ws = sum(1 for c in text if not c.isspace())
                if non_ws > 0 and (cjk_chars / non_ws) > 0.30:
                    result["language"] = "zh"
                    segs = result.get("segments")
                    if isinstance(segs, list):
                        for seg in segs:
                            if (
                                isinstance(seg, dict)
                                and seg.get("language")
                                and not str(seg["language"]).lower().startswith("zh")
                            ):
                                seg["language"] = "zh"
        except Exception:
            # Never let language post-processing break a successful transcription
            pass

        return result

    def get_stats(self) -> dict:
        with self._stats_lock:
            transcribe_count = self._transcribe_count
            total_transcribe_ms = self._total_transcribe_ms
        return {
            "model": self._model_path,
            "loaded": self.is_loaded,
            "running": self._running,
            "transcribe_count": transcribe_count,
            "total_transcribe_ms": round(total_transcribe_ms, 1),
            "avg_transcribe_ms": round(total_transcribe_ms / transcribe_count, 1)
            if transcribe_count > 0
            else 0.0,
        }
