"""MLX-native speech-to-text engine (mlx-audio)."""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from yunshu_common.extras import install_hint

logger = logging.getLogger(__name__)

from .active_tracking import tracks_active
from .asr_live import LiveAudio, Resampler
from .audio_wav import (
    decoded_audio_duration_s,
    wav_audio_duration_s,
    wav_with_true_sizes,
)
from .engine_work import run_engine_work
from .modality_engine import ModalityEngine
from .model_discovery import folder_name, hf_repo_id_for
from .types import EngineConfig

_PROCESSOR_FILES = [
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "normalizer.json",
    "generation_config.json",
]
_REPO_SUFFIXES = ("-mlx", "-bf16", "-fp16", "-4bit", "-8bit", "-q4", "-q8")


def _whisper_base_name(name: str) -> str:
    """``name`` without its MLX / quantization suffixes, in whatever order they were added
    (``whisper-large-v3-mlx-4bit`` -> ``whisper-large-v3``)."""
    while True:
        cut = next((s for s in _REPO_SUFFIXES if name.lower().endswith(s)), None)
        if cut is None:
            return name
        name = name[: -len(cut)]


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
    base = folder_name(model_path)
    if "whisper" not in base.lower():
        return
    if os.path.exists(os.path.join(model_path, "preprocessor_config.json")):
        return  # processor already present
    repo = f"openai/{_whisper_base_name(base)}"
    try:
        from huggingface_hub import snapshot_download

        logger.info(
            "Whisper processor missing in %s — auto-fetching from %s", model_path, repo
        )
        # a snapshot of the Hugging Face cache is not written into: the base repository goes into the cache beside it
        snapshot_download(
            repo,
            local_dir=None if hf_repo_id_for(model_path) else model_path,
            allow_patterns=_PROCESSOR_FILES,
        )
    except Exception as e:
        logger.warning(
            "Could not auto-fetch the Whisper processor from %s (%s); ASR may fail to "
            "load. Place the processor files in %s manually.",
            repo,
            e,
            model_path,
        )


def _whisper_processor(model: Any, model_path: str) -> None:
    """A Whisper model that loaded without its processor answers no request: take the base repository's, and fail
    the load with the reason when there is none."""
    if not hasattr(model, "_processor") or model._processor is not None:
        return
    repo = f"openai/{_whisper_base_name(folder_name(model_path))}"
    try:
        from transformers import WhisperProcessor

        # from disk only: this runs on the MLX thread, and the fetch is done
        model._processor = WhisperProcessor.from_pretrained(repo, local_files_only=True)
    except Exception as e:
        raise RuntimeError(
            f"this Whisper checkpoint has no processor (preprocessor_config.json and the tokenizer files) and "
            f"{repo} could not give one ({type(e).__name__}). Add the files to the model folder."
        ) from e


_TEXT_READERS = ("_processor", "_tokenizer", "tokenizer", "_token_list", "_vocab")


def _require_text_reader(model: Any) -> None:
    """Several families of mlx-audio load without their tokenizer files and say nothing: such a model turns speech
    into an empty or unreadable answer, so the load fails instead."""
    have = [getattr(model, n) for n in _TEXT_READERS if hasattr(model, n)]
    if have and all(reader is None for reader in have):
        raise RuntimeError(
            "this transcription checkpoint has no tokenizer or processor files (tokenizer.json, vocab.json, "
            "preprocessor_config.json and the like, by its family). Add them to the model folder."
        )


def mlx_audio_names(model_path: str) -> dict[str, Any]:
    """What ``load_model`` of mlx-audio needs beside a path: it guesses the model family from the folder's name, which
    in the Hugging Face cache is a commit hash."""
    repo = hf_repo_id_for(model_path)
    if repo is None:
        return {}
    from mlx_audio.utils import get_model_name_parts

    return {"model_name_parts": get_model_name_parts(repo)}


_HINT_NAMES = ("initial_prompt", "system_prompt", "prompt", "context")


def _hint_parameter(model: Any) -> str:
    """The name this model's ``generate`` gives a transcription hint; ValueError when it takes none (upstream would
    swallow it in ``**kwargs`` and the names and terms would have no effect)."""
    import inspect

    have = inspect.signature(model.generate).parameters
    for name in _HINT_NAMES:
        if name in have:
            return name
    raise ValueError("this transcription model takes no prompt: leave it out")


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

    def _fetch_sync(self) -> None:
        # Whisper repos that ship only weights lack the HF processor
        _ensure_whisper_processor(self._model_path)

    def _load_sync(self) -> None:
        """Load the ASR model (sync, called from executor)."""
        try:
            from mlx_audio.stt.utils import load_model
        except ImportError as e:
            raise ImportError(
                f"mlx-audio is required for ASR. Install it with: {install_hint('audio')}"
            ) from e

        from .audio_patches import install_stt

        install_stt()  # mlx-audio fixes after the 0.5.9 pin (whisper no_speech, Qwen3-ASR language)

        model = load_model(self._model_path, **mlx_audio_names(self._model_path))
        _whisper_processor(model, self._model_path)
        _require_text_reader(model)
        self._model = model
        logger.info(f"ASR engine loaded: {self._model_path}")

    def _release(self) -> None:
        self._model = None

    @property
    def can_stream_live(self) -> bool:
        """The model has a session that takes audio as it arrives."""
        return callable(getattr(self._model, "create_streaming_session", None))

    @tracks_active
    async def transcribe_live(self, audio: LiveAudio, on_text) -> str | None:
        """Transcribe ``audio`` while it arrives, one short engine task per step; ``on_text`` gets each new piece.
        Returns the transcript once ``audio`` is closed and decoded, or None when the model stopped before the audio
        did (its token budget)."""
        if self._model is None:
            raise RuntimeError("Engine not started")
        session = await run_engine_work(self, self._model.create_streaming_session)
        resample = Resampler(audio.rate, int(session.input_sample_rate))
        said: list[str] = []
        closed = False
        idle = 0
        while not session.done:
            samples = audio.take()
            if samples is not None:
                session.feed(resample(samples))
            if audio.closed and not closed:
                closed = True
                session.close()
            before = len(session.generated)
            for piece in await run_engine_work(self, session.step):
                said.append(piece)
                on_text(piece)
            idle = 0 if len(session.generated) > before else idle + 1
            if closed:
                if idle > 1000:  # a session that neither decodes nor ends
                    break
            elif idle and not audio.wake.is_set():
                await audio.wake.wait()
        return "".join(said).strip() if closed else None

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
        on_text: Callable[[str], None] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Transcribe audio file. Returns {text, language, segments, duration}. ``on_text`` gets the transcript in
        pieces as the model decodes it (from the MLX thread; a model without steps gives none). ``cancel_event`` (a
        client disconnect) or cancelling the awaiting task drops the transcription while it is still queued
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

        # Silence pre-check: a clip whose loudest sample over the whole clip is under -60 dBFS has nothing to transcribe
        # (audio_silence). The old gate asked for one 30 ms frame above RMS 0.01 and so dropped quiet real speech. The clip
        # is decoded by the audio library's audio_io (WAV of any bit depth / channel count / streamed header, MP3, FLAC,
        # ...), mono, float32; a file it cannot decode skips the check and the ASR model reads it itself.
        if self._vad is not None:
            try:
                from mlx_audio import audio_io

                from .audio_silence import is_silent_samples

                with open(audio_path, "rb") as f:
                    raw = wav_with_true_sizes(f.read())
                samples, file_sr = audio_io.read(
                    io.BytesIO(raw), dtype="float32", nchannels=1
                )
                if file_sr and file_sr > 0:
                    _audio_duration_s = len(samples) / file_sr
                if len(samples) > 0 and is_silent_samples(samples):
                    logger.debug("silence: nothing to transcribe, skipping")
                    return {
                        "text": "",
                        "language": language or "und",
                        "segments": [],
                        "duration": 0.0,
                    }
            except Exception:
                logger.debug(
                    "silence pre-check failed, continuing with transcription",
                    exc_info=True,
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
            if gen_kwargs.get("seed") is None:
                gen_kwargs.pop("seed", None)  # unset: the family's fixed default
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
            if _prompt:
                gen_kwargs.setdefault(_hint_parameter(model), _prompt)
            _granularities = gen_kwargs.pop("timestamp_granularities", None)
            if _granularities and "word" in _granularities:
                gen_kwargs.setdefault("word_timestamps", True)
            try:
                from . import stt_steps

                steps = stt_steps.plan(model, audio_path, gen_kwargs, slice_s)
                if steps is not None:
                    result = yield from stt_steps.tee_text(steps, on_text)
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
        from . import stt_steps

        # only a model whose family reproduces its call path step by step (stt_steps) runs as several tasks; every
        # other model stays one cancellable ``generate`` task
        family = stt_steps.find(model)
        if (
            family is not None
            and (slice_ms > 0 or family.always)
            and family.supported(model, audio_path, {})
        ):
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
