"""MLX-native speech-to-text engine (mlx-audio)."""

from __future__ import annotations

import asyncio
import logging
import struct
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

from .active_tracking import tracks_active
from .audio_wav import (
    decoded_audio_duration_s,
    wav_audio_duration_s,
    wav_data_extent,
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

        # Read audio file once — reuse the bytes for both VAD and LID to avoid
        # double I/O and double memory allocation for large audio files.
        _audio_raw: bytes | None = None
        # Actual audio duration in seconds from WAV header (not inference time).
        # Computed while reading the WAV for VAD; used in the returned dict.
        _audio_duration_s: float | None = None

        # VAD pre-check: skip transcription if no speech detected.
        # Only run VAD on WAV files — non-WAV formats (MP3, FLAC, etc.)
        # are compressed and cannot be decoded by np.frombuffer, which
        # would produce garbage data and false VAD results.
        if self._vad is not None:
            try:
                import numpy as np

                with open(audio_path, "rb") as f:
                    _audio_raw = f.read()
                # Try to detect WAV header and extract raw PCM + sample rate.
                # Real-world WAV files may have JUNK / LIST / etc. chunks before
                # the fmt and data chunks — walk chunks instead of assuming
                # fixed offsets.
                file_sr: int | None = None
                num_channels = 1  # parse from fmt, don't assume mono/16-bit
                bits_per_sample = 16
                is_wav = _audio_raw[:4] == b"RIFF" and _audio_raw[8:12] == b"WAVE"
                pcm = None
                if is_wav:
                    _off = 12  # skip RIFF<size>WAVE
                    data_size = 0
                    while _off + 8 <= len(_audio_raw):
                        chunk_id = _audio_raw[_off : _off + 4]
                        chunk_sz = int.from_bytes(
                            _audio_raw[_off + 4 : _off + 8], "little"
                        )
                        if chunk_id == b"fmt " and chunk_sz >= 16:
                            # PCM fmt: AudioFormat(2) NumChannels(2) SampleRate(4) ByteRate(4) BlockAlign(2) BitsPerSample(2)
                            num_channels = (
                                struct.unpack_from("<H", _audio_raw, _off + 8 + 2)[0]
                                or 1
                            )
                            file_sr = struct.unpack_from(
                                "<I", _audio_raw, _off + 8 + 4
                            )[0]
                            bits_per_sample = (
                                struct.unpack_from("<H", _audio_raw, _off + 8 + 14)[0]
                                or 16
                            )
                        elif chunk_id == b"data":
                            data_size = wav_data_extent(
                                chunk_sz,
                                len(_audio_raw) - (_off + 8),
                                int.from_bytes(_audio_raw[4:8], "little"),
                                len(_audio_raw),
                            )
                            pcm = _audio_raw[_off + 8 : _off + 8 + data_size]
                            if file_sr and file_sr > 0:
                                # bytes-per-frame = bytes/sample × channels (was
                                # hardcoded /2 mono → stereo/24-bit were off by an
                                # integer factor).
                                _bpf = max(
                                    1, (bits_per_sample // 8) * max(1, num_channels)
                                )
                                _audio_duration_s = data_size / _bpf / file_sr
                            break
                        _off += 8 + chunk_sz + (chunk_sz & 1)  # word-align
                    if pcm is None:
                        pcm = _audio_raw  # last-resort: feed raw bytes to VAD
                else:
                    # Non-WAV: skip VAD — compressed audio cannot be decoded
                    # as raw PCM.  Let the ASR model handle it directly.
                    pass
                # Decode PCM by the ACTUAL bit depth + downmix channels (was
                # hardcoded int16 mono → stereo/24-/32-bit decoded to garbage).
                if pcm is not None and len(pcm) > 0:
                    if bits_per_sample == 32:
                        samples = (
                            np.frombuffer(pcm, dtype=np.int32).astype(np.float32)
                            / 2147483648.0
                        )
                    elif bits_per_sample == 24:
                        # 24-bit was decoded as misaligned int16 → garbage waveform
                        # fed to the VAD gate, which could false-negative and SILENTLY return
                        # an empty transcript on valid speech. Decode 3-byte LE frames →
                        # sign-extended int32, scaled by 2^23.
                        _n24 = len(pcm) // 3
                        if _n24 > 0:
                            _b = (
                                np.frombuffer(pcm[: _n24 * 3], dtype=np.uint8)
                                .reshape(_n24, 3)
                                .astype(np.int32)
                            )
                            _i24 = _b[:, 0] | (_b[:, 1] << 8) | (_b[:, 2] << 16)
                            _i24 = np.where(_i24 >= (1 << 23), _i24 - (1 << 24), _i24)
                            samples = _i24.astype(np.float32) / 8388608.0
                        else:
                            samples = np.array([], dtype=np.float32)
                    elif bits_per_sample == 8:
                        samples = (
                            np.frombuffer(pcm, dtype=np.uint8).astype(np.float32)
                            - 128.0
                        ) / 128.0
                    else:  # 16-bit
                        samples = (
                            np.frombuffer(
                                pcm[: len(pcm) // 2 * 2], dtype=np.int16
                            ).astype(np.float32)
                            / 32768.0
                        )
                    if num_channels > 1 and len(samples) >= num_channels:
                        _n = len(samples) // num_channels * num_channels
                        samples = samples[:_n].reshape(-1, num_channels).mean(axis=1)
                else:
                    samples = np.array([], dtype=np.float32)
                # Resample to VAD's expected sample rate if different
                # (VAD models typically expect 16kHz)
                vad_sr = self._vad.sample_rate
                effective_file_sr = file_sr if file_sr is not None else 16000
                if (
                    effective_file_sr != vad_sr
                    and effective_file_sr > 0
                    and len(samples) > 0
                ):
                    try:
                        import scipy.signal

                        num_samples = int(len(samples) * vad_sr / effective_file_sr)
                        samples = scipy.signal.resample(samples, num_samples)
                    except ImportError:
                        pass  # No scipy — proceed with native rate, VAD may be less accurate
                if len(samples) > 0:
                    # Reset the VAD's adaptive state per file. The
                    # single shared EnergyVAD accumulates a noise floor
                    # (_noise_level = 0.95*_noise_level + 0.05*energy) and latches
                    # _is_speaking; reset() was never called, so a loud/long request
                    # polluted the threshold for the NEXT request — a quieter (but valid)
                    # speech file could then fail the gate and return empty text, or a
                    # left-over speaking latch could flip a silent file to "speech". Each
                    # upload is an independent stream, so state must not carry over.
                    self._vad.reset()
                    frame_samples = int(
                        self._vad.sample_rate * self._vad.frame_duration_ms / 1000
                    )
                    speech_detected = False
                    offset = 0
                    # The final partial frame (or a clip shorter than one frame) is
                    # judged too: its energy is computed over the samples it has.
                    while offset < len(samples):
                        frame_data = samples[offset : offset + frame_samples]
                        # EnergyVAD.process_frame expects raw int16 bytes.
                        # *32767 not *32768 — a full-scale +1.0 sample * 32768 = 32768
                        # overflows int16 and wraps to -32768 (every other conversion in
                        # this file uses 32767). Benign for the energy VAD but a latent
                        # footgun; match the rest.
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
                        # is_speech only latches after ~3 CONSECUTIVE loud frames
                        # (the streaming turn-detection design), so a short utterance (<~90ms,
                        # e.g. "yes"/"了") never latches → the file returns an empty transcript
                        # on real speech. For a ONE-SHOT file pre-gate, any single frame clearly
                        # above the base energy threshold is enough to proceed to ASR.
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

        def _transcribe_sync(cancel_flag) -> dict:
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

        t0 = time.monotonic()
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
