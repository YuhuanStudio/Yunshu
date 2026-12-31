from __future__ import annotations

"""OpenAI Audio API compatible router — TTS and ASR endpoints.

Supports:
- /audio/speech — full WAV synthesis (OpenAI-compatible)
- /audio/speech/stream — chunked PCM streaming via SSE
- /audio/transcriptions — ASR (OpenAI-compatible)
- /audio/voices — list available TTS voices
"""

import asyncio
import base64
import contextlib
import json
import logging
import os
import tempfile
from typing import TYPE_CHECKING, Any, cast

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from yunshu_engine.media_facts import translates
from yunshu_engine.tts_engine import list_voices as _engine_list_voices
from yunshu_engine.voice_catalog import PRESET_DESCRIPTIONS

from ..large_body import LargeBodyRoute
from ..model_guards import wrong_modality_detail
from ..streaming import run_with_disconnect_guard
from ._limits import require_text

if TYPE_CHECKING:
    from ..registry import EngineRegistry
from ._api_common import load_media_engine

logger = logging.getLogger(__name__)


async def _cancellable_engine_call(request: Request, call):
    """Await ``call(cancel_event)`` (an engine coroutine taking ``cancel_event=``) and stop it when the
    client disconnects: the engine drops it before the next chunk, or before it starts when it is still
    queued behind other GPU work. A disconnect is a 499, not a 500."""
    cancel = asyncio.Event()
    # speech holds the one GPU thread: a client that left is noticed within 0.1 s, not the second a chat
    # reply is polled at
    out = await run_with_disconnect_guard(
        request, call(cancel), poll_interval=0.1, cancel_event=cancel
    )
    if out is None:
        raise HTTPException(status_code=499, detail="Client disconnected")
    return out


router = APIRouter(tags=["audio"], route_class=LargeBodyRoute)

MAX_AUDIO_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB

AVAILABLE_VOICES = ["alloy", "chelsie", "ethan", "aiden"]

# Content-Type per OpenAI /audio/speech response_format.
_AUDIO_MIME = {
    "mp3": "audio/mpeg",
    # the opus path transcodes with `-f ogg -c:a libopus` → an Ogg-ENCAPSULATED
    # Opus stream (magic "OggS"), so the MIME is audio/ogg (matches OpenAI /audio/speech).
    # "audio/opus" denotes RAW/CMAF Opus packets — strict clients keying on Content-Type
    # mis-handled the Ogg bytes.
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/L16",  # raw 16-bit little-endian samples (OpenAI semantics)
}


def _looks_like_audio(data: bytes) -> bool:
    """True when the bytes start like a container the ASR loaders read (WAV, MP3, Ogg, FLAC, M4A /
    MP4, WebM / Matroska, ADTS AAC, AIFF, AMR). A failure to decode anything else is the caller's
    file, not a server fault."""
    h = data[:16]
    return (
        h[:4] in (b"RIFF", b"OggS", b"fLaC", b"FORM", b"\x1aE\xdf\xa3")
        or h[:3] == b"ID3"
        or h[4:8] == b"ftyp"
        or h[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\xff\xf1", b"\xff\xf9")
        or h[:5] == b"#!AMR"
    )


def _wav_truncation(data: bytes) -> str | None:
    """A reason when a RIFF/WAVE upload's data chunk declares more bytes than the file holds.

    Size 0 and 0xFFFFFFFF are the streaming-writer placeholders and pass; a file with no data chunk
    found is left to the decoder."""
    if not (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"):
        return None
    off = 12
    while off + 8 <= len(data):
        size = int.from_bytes(data[off + 4 : off + 8], "little")
        if data[off : off + 4] == b"data":
            if size not in (0, 0xFFFFFFFF) and off + 8 + size > len(data):
                return (
                    f"The WAV is truncated: its data chunk declares {size} bytes "
                    f"but only {len(data) - off - 8} follow."
                )
            return None
        off += 8 + size + (size & 1)
    return None


def _strip_leading_wav_header(data: bytes) -> bytes:
    """Return raw PCM, stripping a leading RIFF/WAVE header if present.

    synthesize_stream prepends a WAV header to its FIRST chunk,
    but the streaming SSE route sends a separate 'header' event, so the audio payloads
    must be pure PCM — otherwise a client concatenating them gets a 44-byte RIFF blob
    mid-stream. Walks chunks to find 'data' (tolerates non-standard header sizes).
    """
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        off = 12
        while off + 8 <= len(data):
            cid = data[off : off + 4]
            sz = int.from_bytes(data[off + 4 : off + 8], "little")
            if cid == b"data":
                return data[off + 8 :]
            off += 8 + sz + (sz & 1)
        return data[44:]  # fallback: standard 44-byte PCM header
    return data


class _EncodeError(Exception):
    """The reply could not be encoded as the format asked for; the message is for the client."""


def _transcode_wav(wav_bytes: bytes, fmt: str) -> tuple[bytes, str]:
    """The engine's WAV as ``fmt``: ``(payload, media_type)``. A format that cannot be produced is an error, never
    WAV bytes under the name the client asked for (mp3 and the others are encoded in process by PyAV)."""
    if fmt == "wav":
        return wav_bytes, _AUDIO_MIME["wav"]
    try:
        if fmt == "pcm":
            # OpenAI 'pcm' = raw 16-bit little-endian; the L16 mime (RFC 2586) says the rate, since non-24k models
            # (dia: 44100) play at the wrong speed otherwise
            import io
            import wave

            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                mime = (
                    f"audio/L16; rate={wf.getframerate()}; channels={wf.getnchannels()}"
                )
                return wf.readframes(wf.getnframes()), mime
        from yunshu_engine.audio_codec import encode_wav

        return encode_wav(wav_bytes, fmt), _AUDIO_MIME[fmt]
    except ImportError as e:
        raise _EncodeError(
            f"{fmt} needs the PyAV package of the audio extra ({e}): pip install 'yunshu[audio]', "
            "or ask for response_format=wav"
        ) from e
    except Exception as e:
        logger.warning("WAV→%s encoding failed", fmt, exc_info=True)
        raise _EncodeError(
            f"encoding the reply as {fmt} failed; ask for response_format=wav"
        ) from e


async def _transcode_wav_off_loop(wav_bytes: bytes, fmt: str):
    """``_transcode_wav`` in a worker thread: the encode is blocking CPU work that
    froze every other request on the event loop while a speech response was being encoded."""
    return await asyncio.to_thread(_transcode_wav, wav_bytes, fmt)


def _resolve_loaded_model_id(manager, requested: str) -> str | None:
    """Return the canonical model_id of a loaded entry matching `requested`.

    Performs case-insensitive matching against registered model_ids and
    returns the canonical id only if the entry is currently loaded.
    Returns None if no loaded entry matches.
    """
    if not requested or manager is None:
        return None
    requested_lower = requested.lower()
    for entry in manager.list_entries():
        if not entry.is_loaded:
            continue
        if entry.model_id == requested or entry.model_id.lower() == requested_lower:
            return cast(str | None, entry.model_id)
    return None


def _list_tts_voices(registry: EngineRegistry) -> list[str]:
    """Voice catalogue of the loaded TTS engines (single-model engine first)."""

    engines: list = [registry.get_engine()]
    manager = registry.model_manager
    if manager is not None:
        engines += [e.engine for e in manager.list_entries() if e.is_loaded]
    return _engine_list_voices(engines)


def _select_audio_engine(registry: EngineRegistry, manager, model: str, engine_cls):
    """Pick the loaded engine of type `engine_cls` whose model_id matches `model`.

    The ASR and streaming-TTS paths grabbed the FIRST loaded engine of the
    right type and ignored `model` entirely — so with two ASR (or two TTS) models
    loaded, a request for `whisper` could be served by `qwen3-asr` (wrong model, wrong
    sample-rate). _enforce_no_auto_load only proves the model is loaded; it does NOT
    bind engine selection to it. Match by model_id like the non-streaming create_speech
    already does. When `model` is empty (legacy "any loaded engine" default), fall back
    to the first of type to preserve that behavior.
    """
    # Single-model mode: the served model is the global engine (no manager entry),
    # so check it first — `serve -m <tts/asr-model>` otherwise 503'd. registry.get_engine() is
    # None in multi-model mode, so this only fires for single-model serving.
    try:
        _global = registry.get_engine()
        if isinstance(_global, engine_cls):
            return _global
    except Exception:
        pass

    if manager is None:
        return None
    first_of_type = None
    model_lower = model.lower() if model else ""
    for entry in manager.list_entries():
        if not (
            entry.is_loaded and isinstance(getattr(entry, "engine", None), engine_cls)
        ):
            continue
        if first_of_type is None:
            first_of_type = entry.engine
        if model_lower and (
            entry.model_id == model or entry.model_id.lower() == model_lower
        ):
            return entry.engine
    return first_of_type if not model_lower else None


async def _extract_audio_from_video(video_path: str) -> str:
    """Extract the audio track from a video file (PyAV, off the event loop).

    Returns path to a temporary WAV file. Caller is responsible for cleanup.
    """
    from yunshu_engine.audio_codec import NoAudioStreamError, extract_audio_wav

    fd, audio_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        await asyncio.to_thread(extract_audio_wav, video_path, audio_path)
    except NoAudioStreamError:
        with contextlib.suppress(OSError):
            os.unlink(audio_path)
        raise HTTPException(
            status_code=415,
            detail=(
                "Video file contains no audio stream — nothing to transcribe. "
                "Upload a video with an audio track OR extract audio to .wav first."
            ),
        ) from None
    except (ValueError, ImportError) as e:
        with contextlib.suppress(OSError):
            os.unlink(audio_path)
        raise HTTPException(
            status_code=415,
            detail=f"could not extract audio from the video: {str(e)[:300]}",
        ) from None
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(audio_path)
        raise
    return audio_path


def _split_text_segments(text: str, max_chars: int = 300) -> list[str]:
    """Split text into segments at sentence/phrase boundaries.

    Prefers splitting at sentence-ending punctuation (.!?) or commas.
    Falls back to word boundaries, then to hard split.
    """
    if len(text) <= max_chars:
        return [text]

    segments = []
    remaining = text
    while remaining:
        if len(remaining) <= max_chars:
            segments.append(remaining)
            break

        # Look for sentence boundary within max_chars
        split_pos = -1
        for i in range(min(len(remaining), max_chars), max_chars // 2, -1):
            if i < len(remaining) and remaining[i - 1] in ".!?。！？":
                split_pos = i
                break

        # Fall back to comma or semicolon
        if split_pos == -1:
            for i in range(min(len(remaining), max_chars), max_chars // 2, -1):
                if i < len(remaining) and remaining[i - 1] in ",;，、":
                    split_pos = i
                    break

        # Fall back to word/space boundary
        if split_pos == -1:
            for i in range(min(len(remaining), max_chars), max_chars // 2, -1):
                if i < len(remaining) and remaining[i - 1] in " \t\n":
                    split_pos = i
                    break

        # Hard split as last resort
        if split_pos == -1:
            split_pos = max_chars

        segments.append(remaining[:split_pos])
        remaining = remaining[split_pos:].lstrip()

    return segments


# ── TTS (Text-to-Speech) ──


def _speech_instruct(req: Any, engine: Any) -> str | None:
    """The request's own voice description; without one, a default from the voice name (VoiceDesign models need
    one), unless the model takes none."""
    own: str | None = req.instruct
    if own is not None or not getattr(engine, "takes_default_instruct", True):
        return own
    return PRESET_DESCRIPTIONS.get(
        req.voice.lower(), f"A clear {req.voice} voice with natural intonation"
    )


class TTSRequest(BaseModel):
    model: str
    input: str
    voice: str | dict[str, str] = "alloy"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    # mp3 / opus / aac / flac / wav / pcm (_OPENAI_FORMATS); validated below
    response_format: str = "mp3"
    stream_format: str | None = None  # OpenAI: only the audio bytes are served
    # temperature was unbounded → NaN/Inf accepted, downstream
    # sampler produced garbage tokens / crashed. Match chat.py bounds.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    #: how to say it, OpenAI's name; ``instruct`` is mlx-audio's server's
    instructions: str | None = None
    instruct: str | None = None
    # Extended parameters
    # unset: the checkpoint's own sampling (Qwen3-TTS's generation_config says other values than any default here)
    top_k: int | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    # Voice cloning parameters (mlx-audio pattern)
    ref_audio: str | None = None  # Reference audio path for voice cloning
    ref_text: str | None = None  # Reference text for voice cloning
    # Additional mlx-audio parameters
    language: str | None = None  # Language code for multilingual TTS
    seed: int | None = None  # Random seed for reproducibility
    # Segmented streaming (300-char chunks)
    segment_size: int = Field(default=300, ge=50, le=2000)

    @model_validator(mode="after")
    def validate_request(self):
        require_text("model", self.model)
        require_text("input", self.input)
        if self.stream_format not in (None, "audio", "sse"):
            raise ValueError("stream_format: 'audio' or 'sse'")
        if self.instructions is not None:
            if self.instruct not in (None, self.instructions):
                raise ValueError("instructions and instruct differ: send one")
            self.instruct = self.instructions
        # OpenAI TTS API limits input to 4096 chars; allow some slack for legitimate use
        if len(self.input) > 32768:
            raise ValueError(f"input: maximum 32768 characters, got {len(self.input)}")
        if isinstance(self.voice, dict):
            if set(self.voice) != {"id"} or not self.voice["id"].startswith("voice_"):
                raise ValueError("voice: custom voice requires a local voice id")
        elif not self.voice or not self.voice.strip():
            raise ValueError("voice: field is required and cannot be empty")
        # was hard-rejecting anything but "wav".
        # Broke OpenAI SDK which defaults to mp3. Fixed only the
        # OUTER validator; this INNER Pydantic validator was missed.
        _OPENAI_FORMATS = ("mp3", "opus", "aac", "flac", "wav", "pcm")
        if self.response_format not in _OPENAI_FORMATS:
            raise ValueError(
                f"response_format: unsupported format '{self.response_format}'. "
                f"Allowed: {', '.join(_OPENAI_FORMATS)}."
            )
        # Reject obviously suspicious ref_audio paths (path traversal / non-local schemes).
        # ref_audio is meant for trusted local voice-clone reference files; treat URI
        # schemes (http, file, ftp, etc.) and traversal sequences as invalid input.
        if self.ref_audio is not None:
            ra = self.ref_audio.strip()
            if not ra:
                raise ValueError("ref_audio: must not be blank")
            if "://" in ra or ra.startswith("file:"):
                raise ValueError(
                    "ref_audio: URI schemes are not allowed; provide a local filesystem path"
                )
            if ".." in ra.replace("\\", "/").split("/"):
                raise ValueError(
                    "ref_audio: path traversal segments ('..') are not allowed"
                )
            # a path of this machine follows the rule of every other local media path; a relative one starts at
            # the media folder, not where the server happens to run
            import os as _os

            from yunshu_engine import settings
            from yunshu_engine.paths import confine_local_media, media_dir

            if not settings.get_bool("YUNSHU_ALLOW_LOCAL_FILES"):
                ra = _os.path.join(media_dir(), ra)
            try:
                self.ref_audio = confine_local_media(ra)
            except ValueError:
                raise ValueError(
                    "ref_audio: only files under YUNSHU_MEDIA_DIR may be named "
                    "(set YUNSHU_ALLOW_LOCAL_FILES=1 to permit local files)"
                ) from None
        return self


async def _parse_tts_request(request: Request) -> TTSRequest:
    """Parse a TTS request from either JSON or multipart form body.

    OpenAI's /v1/audio/speech accepts JSON; some clients (and our own WebUI
    wave) post multipart to share the same form-encoded contract used by
    /audio/transcriptions. Accept both, mapping common form aliases (e.g.
    "format" → "response_format") for OpenAI parity.
    """
    ctype = (request.headers.get("content-type") or "").lower()
    if ctype.startswith("multipart/form-data") or ctype.startswith(
        "application/x-www-form-urlencoded"
    ):
        form = await request.form()

        def _f(*names, default=None):
            for n in names:
                if n in form:
                    return form[n]
            return default

        def _to_float(v, default):
            if v is None or v == "":
                return default
            try:
                return float(v)
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400, detail=f"invalid numeric value: {v!r}"
                ) from None

        def _to_int(v, default):
            if v is None or v == "":
                return default
            try:
                return int(v)
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400, detail=f"invalid integer value: {v!r}"
                ) from None

        payload = {
            "model": _f("model", default=""),
            "input": _f("input", "text", default=""),
            "voice": _f("voice", default="alloy"),
            "speed": _to_float(_f("speed"), 1.0),
            # OpenAI uses "response_format"; accept "format" as a permissive alias.
            "response_format": _f("response_format", "format", default="mp3"),
            "instruct": _f("instruct"),
            "instructions": _f("instructions"),
            "stream_format": _f("stream_format"),
            "ref_audio": _f("ref_audio"),
            "ref_text": _f("ref_text"),
            "language": _f("language"),
            "top_k": _to_int(_f("top_k"), None),
            "top_p": _to_float(_f("top_p"), None),
            "repetition_penalty": _to_float(_f("repetition_penalty"), None),
            "max_tokens": _to_int(_f("max_tokens"), None),
            "segment_size": _to_int(_f("segment_size"), 300),
        }
        # Optional numerics — only set when provided so Optional[None] survives.
        if (_t := _f("temperature")) is not None and _t != "":
            payload["temperature"] = _to_float(_t, None)
        if (_s := _f("seed")) is not None and _s != "":
            payload["seed"] = _to_int(_s, None)
        try:
            return TTSRequest(**payload)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"invalid form body: {exc}"
            ) from None

    # Default: JSON
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"invalid JSON body: {exc}"
        ) from None
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")
    try:
        return TTSRequest(**body)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"invalid TTS request: {exc}"
        ) from None


async def _speech_events(engine: Any, req: Any, request: Request):
    """OpenAI's ``stream_format="sse"``: ``speech.audio.delta`` pieces of the file asked for as the model makes them,
    then ``speech.audio.done``. A model that decodes while it generates (the chunked families of speech_traits) sends
    a piece every ``YUNSHU_TTS_STREAM_INTERVAL``; the others send one per text segment."""
    from yunshu_engine.audio_codec import StreamEncoder
    from yunshu_engine.audio_wav import DEFAULT_SAMPLE_RATE

    cancel = asyncio.Event()

    def event(body: dict) -> str:
        return f"data: {json.dumps(body)}\n\n"

    def delta(data: bytes) -> str:
        return event(
            {
                "type": "speech.audio.delta",
                "audio": base64.b64encode(data).decode("ascii"),
            }
        )

    def failed(message: str) -> str:
        return event(
            {"type": "error", "error": {"type": "server_error", "message": message}}
        )

    async def events():
        rate = int(getattr(engine, "sample_rate", DEFAULT_SAMPLE_RATE))
        encoder = StreamEncoder(req.response_format, rate)
        text = req.input
        if len(text) > req.segment_size and not getattr(
            engine, "splits_long_text", False
        ):
            segments = _split_text_segments(text, req.segment_size)
        else:
            segments = [text]
        whole = engine.text_language(text, req.voice, req.language)
        spoken = {} if whole is None else {"lang_code": whole}
        instruct = _speech_instruct(req, engine)
        for segment in segments:
            first = True
            async for chunk in engine.synthesize_stream(
                text=segment,
                voice=req.voice,
                speed=req.speed,
                temperature=req.temperature,
                instruct=instruct,
                cancel_event=cancel,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                max_tokens=req.max_tokens,
                ref_audio=req.ref_audio,
                ref_text=req.ref_text,
                language=req.language,
                seed=req.seed,
                **spoken,
            ):
                if chunk.get("error"):
                    yield failed(chunk.get("missing_package") or "TTS synthesis failed")
                    return
                if chunk.get("is_final"):
                    continue
                audio = chunk["audio"]
                if first:
                    audio, first = _strip_leading_wav_header(audio), False
                if data := encoder.feed(audio):
                    yield delta(data)
        if data := encoder.close():
            yield delta(data)
        yield event({"type": "speech.audio.done"})

    from ..streaming import with_sse_keepalive

    try:
        async for piece in with_sse_keepalive(
            events(), http_request=request, cancel_event=cancel
        ):
            yield piece
    except MemoryError:
        yield failed("Out of GPU memory")
    except ValueError as e:
        yield failed(str(e))
    except Exception as e:  # noqa: BLE001 - said in the stream, logged here
        logger.error("TTS streaming error: %s", e, exc_info=True)
        yield failed("TTS synthesis failed")


@router.post("/audio/speech", response_class=Response)
async def create_speech(request: Request) -> Response:
    """Generate speech from text (OpenAI /v1/audio/speech compatible).

    Accepts JSON body (OpenAI default) or multipart/form-data (OpenAI parity
    with /audio/transcriptions). Form fields mirror the JSON schema; "format"
    is accepted as an alias for "response_format".
    """
    registry = request.app.state.registry
    req = await _parse_tts_request(request)
    from ..auth_guard import check_permission as _check_permission
    from .models import check_model_access

    _check_permission(request, "can_infer")
    check_model_access(request, req.model)
    from ..x_yunshu import account_tokens, approx_tokens

    # speech counts against the key's tokens_per_day
    account_tokens(prompt=approx_tokens(req.input))
    from ..modality_metrics import note, wav_seconds

    note(model=req.model, chars=len(req.input or ""))
    manager = registry.model_manager
    # single-model mode has no manager; _select_audio_engine resolves the global
    # engine, and a missing audio model 404s below.

    # Find the TTS engine — the single-model global engine, or the loaded one whose
    # model_id matches (handles manager=None in single-model mode).
    from yunshu_engine.tts_engine import TTSEngine

    tts_engine = _select_audio_engine(registry, manager, req.model, TTSEngine)

    if tts_engine is None and manager is not None:
        # Try loading by model name
        tts_engine = await load_media_engine(manager, req.model)
        if tts_engine is None:
            raise HTTPException(
                status_code=404, detail=f"TTS model '{req.model}' not found."
            )

    from yunshu_engine.tts_engine import TTSEngine

    if not isinstance(tts_engine, TTSEngine):
        # re-select by model_id (was: first loaded TTSEngine, wrong-model
        # sibling of the streaming/ASR keystone) rather than grabbing any of the type.
        _matched = _select_audio_engine(registry, manager, req.model, TTSEngine)
        if _matched is not None:
            tts_engine = _matched
        if not isinstance(tts_engine, TTSEngine):
            raise HTTPException(
                status_code=404,
                detail=wrong_modality_detail(registry, "tts", req.model)
                or f"No TTS engine available for '{req.model}'",
            )

    # OpenAI default response_format is `mp3`. Prior code
    # rejected anything other than `wav` → vanilla `openai` SDK calls of
    # `client.audio.speech.create(...)` returned HTTP 400. Now accept the
    # full OpenAI spec set (mp3/opus/aac/flac/wav/pcm).
    _OPENAI_SUPPORTED = ("mp3", "opus", "aac", "flac", "wav", "pcm")
    if req.response_format not in _OPENAI_SUPPORTED:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format '{req.response_format}'. "
            f"Allowed: {', '.join(_OPENAI_SUPPORTED)}.",
        )
    from ._api_common import file_access_for
    from .voices import resolve_voice

    with file_access_for(request):
        req = resolve_voice(req, tts_engine)
    if req.stream_format == "sse":
        try:  # what this model cannot do is a 400 before the stream starts
            tts_engine.check_options(
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                max_tokens=req.max_tokens,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        return StreamingResponse(
            _speech_events(tts_engine, req, request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
    try:
        instruct = _speech_instruct(req, tts_engine)

        wav_bytes = await _cancellable_engine_call(
            request,
            lambda cancel: tts_engine.synthesize(
                cancel_event=cancel,
                text=req.input,
                voice=req.voice,
                speed=req.speed,
                temperature=req.temperature,
                instruct=instruct,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                max_tokens=req.max_tokens,
                ref_audio=req.ref_audio,
                ref_text=req.ref_text,
                language=req.language,
                seed=req.seed,
            ),
        )
    except MemoryError:
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except ValueError as e:
        # bad-input ValueError → 400 not 500
        logger.warning(f"TTS validation: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from None
    except ImportError as e:
        # a text package of this model's language is not installed: say which, a retry cannot help
        logger.error(f"TTS package missing: {e}")
        raise HTTPException(status_code=503, detail=str(e)) from None
    except Exception as e:
        logger.error(f"TTS synthesis error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Speech synthesis failed") from None

    note(audio_s=wav_seconds(wav_bytes))
    try:
        payload, media_type = await _transcode_wav_off_loop(
            wav_bytes, req.response_format
        )
    except _EncodeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from None
    headers = {
        "Content-Disposition": f"attachment; filename=speech.{req.response_format}"
    }
    if getattr(
        wav_bytes, "cut", False
    ):  # the model ran out of tokens before the text ended
        headers["X-Yunshu-Audio-Truncated"] = "max_tokens"
    return Response(content=payload, media_type=media_type, headers=headers)


@router.post("/audio/speech/stream")
async def stream_speech(req: TTSRequest, request: Request):
    """Stream TTS synthesis as SSE events with audio chunks.

    Streamed chunks are always raw PCM16 (the `X-Audio-Format: pcm-s16le` header
    reports it) — `response_format` (mp3/opus/…) applies only to the non-streaming
    /audio/speech route, since per-chunk transcoding isn't supported. Clients that
    need a compressed container should use the non-streaming endpoint.
    """
    registry = request.app.state.registry
    from ..auth_guard import check_permission as _check_permission
    from .models import check_model_access

    _check_permission(request, "can_infer")
    check_model_access(request, req.model)
    from ..modality_metrics import note

    note(model=req.model, chars=len(req.input or ""))
    manager = registry.model_manager
    # single-model mode has no manager; _select_audio_engine resolves the global
    # engine, and a missing audio model 404s below.

    from yunshu_engine.audio_wav import (
        DEFAULT_SAMPLE_RATE,
        streaming_wav_header,
    )
    from yunshu_engine.tts_engine import TTSEngine

    # match by model_id (was: first loaded TTSEngine, ignoring req.model —
    # a `dia` stream could be served by `kokoro`, defeating the per-model rate).
    tts_engine = _select_audio_engine(registry, manager, req.model, TTSEngine)
    if tts_engine is None and manager is not None:
        tts_engine = await load_media_engine(manager, req.model)

    if not isinstance(tts_engine, TTSEngine):
        raise HTTPException(
            status_code=404,
            detail=wrong_modality_detail(registry, "tts", req.model)
            or (
                f"TTS model '{req.model}' not found."
                if req.model
                else "No TTS engine available"
            ),
        )

    from ._api_common import file_access_for
    from .voices import resolve_voice

    with file_access_for(request):
        req = resolve_voice(req, tts_engine)

    # Check before the streaming response commits its status.
    try:
        if hasattr(tts_engine, "prepare_language"):
            # resolve_voice converts custom voice objects to a named voice above.
            await tts_engine.prepare_language(
                req.input, cast(str, req.voice), req.language
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # advertise the model's REAL output rate (was hardcoded 24000
    # in both the SSE header event and X-Sample-Rate — non-24k models like dia=44100
    # played at the wrong speed/pitch).
    _sr = int(getattr(tts_engine, "sample_rate", DEFAULT_SAMPLE_RATE))

    try:  # what this model cannot do is a 400 before the stream starts
        tts_engine.check_options(
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            max_tokens=req.max_tokens,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None

    # Register with request tracker for cancellation support
    import uuid as _uuid

    _tts_id = f"tts-{_uuid.uuid4().hex[:24]}"
    from yunshu_engine.request_tracker import get_request_tracker

    _tts_tracker = get_request_tracker()
    _tts_gen = _tts_tracker.register(_tts_id, req.model)

    async def _audio_stream():
        # Emit a WAV header in the first event so the client can construct
        # a playable stream.  data_size=0 signals "unknown length" which most
        # WAV players handle gracefully.
        wav_hdr_b64 = base64.b64encode(streaming_wav_header(_sr)).decode("ascii")
        yield f"data: {json.dumps({'type': 'header', 'wav_header': wav_hdr_b64, 'sample_rate': _sr})}\n\n"
        # The engine's synthesize_stream prepends its OWN WAV header to the first audio
        # chunk OF EACH segment (each segment is a separate synthesize_stream call); we
        # already sent one standalone 'header' event, so strip that embedded header from
        # the first audio chunk of EVERY segment, else clients concatenating the audio
        # payloads get a spurious 44-byte RIFF blob at each segment boundary → audible
        # click/garbage. (Bug: this flag used to be set ONCE before the loop, so only
        # segment 0's header was stripped — every later segment leaked its header.)

        stream_instruct = _speech_instruct(req, tts_engine)

        # Split long text into segments for progressive synthesis
        text = req.input
        if len(text) > req.segment_size and not getattr(
            tts_engine, "splits_long_text", False
        ):
            segments = _split_text_segments(text, req.segment_size)
        else:
            segments = [text]

        try:
            whole = tts_engine.text_language(text, req.voice, req.language)
        except ValueError as e:
            yield f"data: {json.dumps({'type': 'error', 'error': {'message': str(e), 'type': 'invalid_request_error'}})}\n\n"
            yield "data: [DONE]\n\n"
            return
        spoken = {} if whole is None else {"lang_code": whole}

        for seg_idx, segment in enumerate(segments):
            if _tts_gen.cancel_event.is_set():
                yield f"data: {json.dumps({'type': 'cancelled'})}\n\n"
                return
            _first_audio = (
                True  # strip the embedded WAV header on THIS segment's first chunk
            )
            async for chunk in tts_engine.synthesize_stream(
                text=segment,
                voice=req.voice,
                speed=req.speed,
                temperature=req.temperature,
                instruct=stream_instruct,
                cancel_event=_tts_gen.cancel_event,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                max_tokens=req.max_tokens,
                ref_audio=req.ref_audio,
                ref_text=req.ref_text,
                language=req.language,
                seed=req.seed,
                **spoken,
            ):
                if _tts_gen.cancel_event.is_set():
                    yield f"data: {json.dumps({'type': 'cancelled'})}\n\n"
                    return
                if chunk.get("error"):
                    # the engine signalled a mid-synthesis failure (previously a bare
                    # None that silently truncated the stream with NO terminal event). Surface a
                    # proper error event + [DONE] and stop — don't fall through to more segments.
                    # (Checked BEFORE is_final because the error chunk carries both.)
                    yield f"data: {json.dumps({'type': 'error', 'error': {'message': chunk.get('missing_package') or 'TTS synthesis failed', 'type': 'server_error'}})}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                if chunk.get("is_final"):
                    if chunk.get("cut"):
                        yield f"data: {json.dumps({'type': 'truncated', 'reason': 'max_tokens', 'segment': seg_idx})}\n\n"
                    if seg_idx == len(segments) - 1:
                        yield f"data: {json.dumps({'type': 'done'})}\n\n"
                        yield "data: [DONE]\n\n"
                    continue
                _audio_bytes = chunk["audio"]
                if _first_audio:
                    _audio_bytes = _strip_leading_wav_header(_audio_bytes)
                    _first_audio = False
                pcm_b64 = base64.b64encode(_audio_bytes).decode("ascii")
                yield f"data: {json.dumps({'type': 'audio', 'audio': pcm_b64, 'text': chunk.get('text', ''), 'segment': seg_idx})}\n\n"

    from ..streaming import with_sse_keepalive

    async def _wrapped_stream():
        try:
            async for event in with_sse_keepalive(
                _audio_stream(),
                http_request=request,
                cancel_event=_tts_gen.cancel_event,
            ):
                yield event.encode("utf-8") if isinstance(event, str) else event
        except MemoryError:
            yield f"data: {json.dumps({'error': {'message': 'Out of GPU memory', 'type': 'memory_error'}})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"TTS streaming error: {e}", exc_info=True)
            yield f"data: {json.dumps({'error': {'message': 'TTS synthesis failed', 'type': 'server_error'}})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        finally:
            _tts_tracker.unregister(_tts_id)

    return StreamingResponse(
        _wrapped_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Audio-Format": "pcm-s16le",
            "X-Sample-Rate": str(_sr),
        },
    )


# ── ASR (Speech-to-Text / Transcriptions) ──


def _transcript_events(text: str) -> Response:
    """``stream=true``: the transcript as OpenAI's events. The ASR models transcribe a file in one
    pass, so one delta carries all of it."""
    events = (
        {"type": "transcript.text.delta", "delta": text},
        {"type": "transcript.text.done", "text": text},
    )
    body = "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events)
    return Response(content=body, media_type="text/event-stream")


def _transcription_response(result: dict, response_format: str, content: bytes) -> dict:
    """The response of a finished (or skipped, silent) transcription in the requested format."""
    from ..modality_metrics import note, wav_seconds

    resp = {
        "text": result.get("text", ""),
        "language": result.get("language"),
    }
    if result.get("segments"):
        resp["segments"] = result["segments"]
    if result.get("duration"):
        resp["duration"] = result["duration"]
    note(audio_s=result.get("duration") or wav_seconds(content))

    from ..x_yunshu import account_tokens, approx_tokens

    account_tokens(completion=approx_tokens(result.get("text")))
    # Handle response_format variants per OpenAI API
    if response_format == "verbose_json":
        # verbose_json always includes these fields (even if empty)
        resp.setdefault("task", "transcribe")  # OpenAI verbose_json carries task
        resp.setdefault("segments", [])
        resp.setdefault("duration", 0.0)
        # pad segments to the full OpenAI verbose_json segment schema so strict
        # SDK consumers that read avg_logprob/no_speech_prob/tokens don't get a partial obj.
        resp["segments"] = _normalize_verbose_segments(cast(list, resp.get("segments")))
        if "words" not in resp and result.get("words"):
            resp["words"] = result["words"]
    elif response_format == "text":
        return cast(
            dict, Response(content=result.get("text", ""), media_type="text/plain")
        )
    elif response_format == "srt":
        return cast(
            dict,
            Response(
                content=_format_srt(result.get("segments", [])),
                media_type="text/plain",
            ),
        )
    elif response_format == "vtt":
        return cast(
            dict,
            Response(
                content=_format_vtt(result.get("segments", [])),
                media_type="text/vtt",
            ),
        )
    return resp


@router.post("/audio/transcriptions")
async def create_transcription(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(...),
    language: str | None = Form(None),
    response_format: str = Form("json"),
    prompt: str | None = Form(None),
    # default None (not 0.0). Forcing a scalar 0.0 on the ASR path disabled
    # Whisper's temperature-FALLBACK decoding (its default is a tuple 0.0,0.2,…,1.0 that
    # retries on compression/logprob failure) — hurting robustness on hard audio. None →
    # the engine omits the param so the model uses its own (fallback) default; an explicit
    # value is still honored.
    temperature: float | None = Form(None, ge=0.0, le=1.0),
    # Yunshu extension: seeds the sampling Whisper's temperature fallback may use (unset: a fixed default, so the same clip
    # and settings always give the same transcript; the process-global RNG is never touched)
    seed: int | None = Form(None),
    stream: bool = Form(False),
    timestamp_granularities: list[str] | None = Form(None),
    # the official OpenAI SDK sends the multipart key literally as
    # `timestamp_granularities[]` (PHP-style array). FastAPI binds by exact key, so
    # without this alias the SDK's request never reached the param → word_timestamps
    # was never enabled → verbose_json.words came back empty. Accept both spellings.
    timestamp_granularities_bracket: list[str] | None = Form(
        None, alias="timestamp_granularities[]"
    ),
    include: list[str] | None = Form(None),
    include_bracket: list[str] | None = Form(None, alias="include[]"),
    chunking_strategy: str | None = Form(None),
    known_speaker_names: list[str] | None = Form(None, alias="known_speaker_names[]"),
    known_speaker_references: list[str] | None = Form(
        None, alias="known_speaker_references[]"
    ),
    # declared so they can be named in the 400 below: an undeclared multipart field is
    # dropped by the form parser and the client is never told its request was not served
    keywords: str | None = Form(None),
    languages: list[str] | None = Form(None),
    languages_bracket: list[str] | None = Form(None, alias="languages[]"),
) -> dict:
    """Transcribe audio file (OpenAI /v1/audio/transcriptions compatible)."""
    registry = request.app.state.registry
    if stream and response_format not in ("json", "text"):
        raise HTTPException(
            status_code=400, detail="stream: only with response_format json or text"
        )

    def _answer(result: dict, fmt: str, content: bytes) -> dict:
        answer = _transcription_response(result, fmt, content)
        if stream:  # FastAPI sends a Response as it is
            return cast(dict, _transcript_events(result.get("text", "")))
        return answer

    from ..auth_guard import check_permission as _check_permission
    from .models import check_model_access

    timestamp_granularities = timestamp_granularities or timestamp_granularities_bracket
    _check_permission(request, "can_infer")
    # OpenAI's fields that nothing here does; "auto" chunking is what happens to every file
    for name, value in (
        ("include", include or include_bracket),
        ("known_speaker_names", known_speaker_names),
        ("known_speaker_references", known_speaker_references),
        ("chunking_strategy", chunking_strategy not in (None, "auto")),
        ("keywords", keywords),
        ("languages", languages or languages_bracket),
    ):
        if value:
            raise HTTPException(
                status_code=400, detail=f"{name}: not supported here; leave it out"
            )
    if not model or not model.strip():
        raise HTTPException(
            status_code=400, detail="model: field is required and cannot be empty"
        )
    # validate response_format (mirrors TTS/STS). The handler is an
    # if/elif chain with no final else, so an unknown value (a typo, or a format we
    # don't support) silently fell through to the default json shape with a 200 — the
    # client never learned its request was wrong.
    _VALID_ASR_FORMATS = {"json", "text", "srt", "vtt", "verbose_json"}
    if response_format not in _VALID_ASR_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"response_format must be one of {sorted(_VALID_ASR_FORMATS)}, got '{response_format}'",
        )
    check_model_access(request, model)
    from ..modality_metrics import note

    note(model=model)

    manager = registry.model_manager
    # single-model mode has no manager; _select_audio_engine resolves the global
    # engine, and a missing audio model 404s below.

    # Find ASR engine — match by model_id (was: first loaded ASREngine,
    # ignoring `model` → a request for whisper served by qwen3-asr when both loaded).
    from yunshu_engine.asr_engine import ASREngine

    asr_engine = _select_audio_engine(registry, manager, model, ASREngine)

    if (
        asr_engine is None
        and manager is not None
        and model in getattr(manager, "_entries", {})
    ):
        # a digitally silent upload for a known, not yet loaded model: answer empty without loading it
        from yunshu_engine.audio_silence import is_silent_bytes

        raw = await file.read()
        await file.seek(0)
        if len(raw) <= MAX_AUDIO_UPLOAD_BYTES and await asyncio.to_thread(
            is_silent_bytes, raw
        ):
            return _answer(
                {
                    "text": "",
                    "language": language or "und",
                    "segments": [],
                    "duration": 0.0,
                },
                response_format,
                raw,
            )

    if asr_engine is None and manager is not None:
        asr_engine = await load_media_engine(manager, model)
        if asr_engine is None:
            raise HTTPException(
                status_code=404, detail=f"ASR model '{model}' not found."
            )

    if not isinstance(asr_engine, ASREngine):
        raise HTTPException(
            status_code=404,
            detail=wrong_modality_detail(registry, "asr", model)
            or f"No ASR engine for '{model}'",
        )

    # Save uploaded file to temp location
    content = await file.read()
    if len(content) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file too large: {len(content)} bytes (max {MAX_AUDIO_UPLOAD_BYTES})",
        )

    if (why := _wav_truncation(content)) is not None:
        raise HTTPException(status_code=400, detail=why)

    # Whitelist safe audio + video extensions
    _SAFE_AUDIO = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm", ".aac"}
    _VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".ts", ".mts"}
    raw_suffix = os.path.splitext(file.filename or "audio.wav")[1].lower()

    fd, tmp_path = tempfile.mkstemp(
        suffix=raw_suffix if raw_suffix in _SAFE_AUDIO | _VIDEO_EXTENSIONS else ".wav"
    )
    asr_path = tmp_path  # Initialize before try so finally can always access it
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)

        # If video file, extract the audio track (PyAV)
        if raw_suffix in _VIDEO_EXTENSIONS:
            asr_path = await _extract_audio_from_video(tmp_path)

        result = await _cancellable_engine_call(
            request,
            lambda cancel: asr_engine.transcribe(
                audio_path=asr_path,
                language=language,
                prompt=prompt,
                temperature=temperature,
                seed=seed,
                timestamp_granularities=timestamp_granularities,
                cancel_event=cancel,
            ),
        )
    except HTTPException:
        raise
    except MemoryError:
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except ValueError as e:
        # Caller-supplied validation failures (bad language code, prompt, etc.)
        raise HTTPException(status_code=400, detail=str(e)) from None
    except Exception as e:
        if not _looks_like_audio(content):
            # undecodable upload (not an audio container at all): a client error, not a 500
            logger.warning("ASR upload is not audio: %s", e)
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not audio the server can decode "
                "(supported: wav, mp3, ogg, flac, m4a, webm, aac).",
            ) from None
        logger.error(f"ASR transcription error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Audio transcription failed"
        ) from None
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        # Clean up extracted audio if it was a video
        if asr_path != tmp_path:
            with contextlib.suppress(OSError):
                os.unlink(asr_path)

    return _answer(result, response_format, content)


@router.post("/audio/translations")
async def create_translation(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(...),
    response_format: str = Form("json"),
    prompt: str | None = Form(None),
    temperature: float | None = Form(None, ge=0.0, le=1.0),
):
    """Translate audio into English (OpenAI /v1/audio/translations compatible).

    OpenAI semantics: decode non-English speech and emit the text in English. This is
    a Whisper-family capability (task="translate"); source-language-only backends like
    Qwen3-ASR can't do it, so for those we return an honest 501 rather than
    mis-"translating" (which would just transcribe in the source language).
    """
    registry = request.app.state.registry
    from ..auth_guard import check_permission as _check_permission
    from .models import check_model_access

    _check_permission(request, "can_infer")
    if not model or not model.strip():
        raise HTTPException(
            status_code=400, detail="model: field is required and cannot be empty"
        )
    _VALID_ASR_FORMATS = {"json", "text", "srt", "vtt", "verbose_json"}
    if response_format not in _VALID_ASR_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"response_format must be one of {sorted(_VALID_ASR_FORMATS)}, got '{response_format}'",
        )
    check_model_access(request, model)
    from ..modality_metrics import note

    note(model=model)

    manager = registry.model_manager
    from yunshu_engine.asr_engine import ASREngine

    asr_engine = _select_audio_engine(registry, manager, model, ASREngine)
    if asr_engine is None and manager is not None:
        asr_engine = await load_media_engine(manager, model)
    if not isinstance(asr_engine, ASREngine):
        raise HTTPException(
            status_code=404,
            detail=wrong_modality_detail(registry, "asr", model)
            or f"ASR model '{model}' not found.",
        )

    # Gate on a translate-capable (Whisper-family) model — task="translate" is a Whisper
    # feature. Detect via the loaded model path / requested id.
    _mname = (getattr(asr_engine, "_model_path", "") or "").lower()
    if not (translates(_mname) or translates(model or "")):
        raise HTTPException(
            status_code=501,
            detail=(
                "The loaded ASR model does not support translation (Whisper-only). "
                "Load a Whisper model for /v1/audio/translations, or use "
                "/v1/audio/transcriptions followed by an LLM translation step."
            ),
        )

    content = await file.read()
    if len(content) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file too large: {len(content)} bytes (max {MAX_AUDIO_UPLOAD_BYTES})",
        )
    _SAFE_AUDIO = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm", ".aac"}
    _VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".ts", ".mts"}
    raw_suffix = os.path.splitext(file.filename or "audio.wav")[1].lower()
    fd, tmp_path = tempfile.mkstemp(
        suffix=raw_suffix if raw_suffix in _SAFE_AUDIO | _VIDEO_EXTENSIONS else ".wav"
    )
    asr_path = tmp_path
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        if raw_suffix in _VIDEO_EXTENSIONS:
            asr_path = await _extract_audio_from_video(tmp_path)
        # task="translate" → Whisper decodes into English regardless of source language.
        result = await _cancellable_engine_call(
            request,
            lambda cancel: asr_engine.transcribe(
                audio_path=asr_path,
                prompt=prompt,
                temperature=temperature,
                task="translate",
                cancel_event=cancel,
            ),
        )
    except HTTPException:
        raise
    except MemoryError:
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    except Exception as e:
        logger.error(f"ASR translation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Audio translation failed"
        ) from None
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        if asr_path != tmp_path:
            with contextlib.suppress(OSError):
                os.unlink(asr_path)

    from ..x_yunshu import account_tokens, approx_tokens

    account_tokens(completion=approx_tokens(result.get("text")))
    note(audio_s=result.get("duration"))
    if response_format == "text":
        return Response(content=result.get("text", ""), media_type="text/plain")
    if response_format == "srt":
        return Response(
            content=_format_srt(result.get("segments", [])), media_type="text/plain"
        )
    if response_format == "vtt":
        return Response(
            content=_format_vtt(result.get("segments", [])), media_type="text/plain"
        )
    resp: dict = {"text": result.get("text", "")}
    if response_format == "verbose_json":
        resp["task"] = "translate"
        resp["language"] = "english"
        resp["duration"] = result.get("duration", 0.0)
        resp["segments"] = _normalize_verbose_segments(result.get("segments", []))
    return resp


async def _list_custom_as(request, fn):
    from ._api_common import file_access_for

    with file_access_for(request):
        return await asyncio.to_thread(fn)


@router.get("/audio/voices")
async def list_voices(request: Request, model: str | None = None) -> dict:
    """The voices of ``model``, or of the loaded speech model, and the caller's saved ones. Beside OpenAI's ``id``
    and ``object`` each built-in voice carries what is known of it: ``name``, ``languages``, ``gender``, ``grade``,
    ``description``, ``pitch`` (measured), ``preview``. A model that is not loaded answers from its folder."""
    registry = request.app.state.registry
    from ..auth_guard import check_permission as _check_permission
    from .voice_preview import described, model_folder
    from .voices import list_custom_voices

    _check_permission(request, "can_infer")
    facts: list[dict] | None = None
    if model:
        from .models import check_model_access

        check_model_access(request, model)
        found = model_folder(registry, model)
        if found is None:
            raise HTTPException(404, detail=f"Model '{model}' not found.")
        facts = await asyncio.to_thread(described, *found)
    data = facts
    if data is None:
        speaking = _speech_model(registry, model)
        by_id = {v["id"]: v for v in (described(*speaking) if speaking else None) or ()}
        data = [
            by_id.get(v, {"id": v, "object": "voice"})
            for v in _list_tts_voices(registry)
        ]
    custom = [
        {**v, "custom": True, "kind": "custom", "preview": True}
        for v in await _list_custom_as(request, list_custom_voices)
    ]
    return {"object": "list", "data": data + custom}


def _speech_model(
    registry: EngineRegistry, model: str | None
) -> tuple[str, str] | None:
    """``(id, folder)`` of the loaded speech engine whose voices an unnamed list shows."""
    from pathlib import Path

    from yunshu_engine.tts_engine import TTSEngine

    manager = registry.model_manager
    if manager is not None:
        for e in manager.list_entries():
            if e.is_loaded and isinstance(e.engine, TTSEngine):
                return e.model_id, e.model_path
        return None
    path = getattr(registry.get_engine(), "_model_path", None)
    return (Path(path).name, path) if path else None


def _normalize_verbose_segments(segments: list) -> list[dict]:
    """Pad each transcription segment to the OpenAI verbose_json segment schema.

    OpenAI verbose_json segments carry id/seek/start/end/text/tokens/temperature/
    avg_logprob/compression_ratio/no_speech_prob. The engine emits only whatever the
    underlying mlx-audio model produced (typically text/start/end[/words]), so strict
    OpenAI-SDK consumers that type-validate segments or read avg_logprob/no_speech_prob got
    a partial object. Pad the missing fields with neutral defaults while preserving every
    real value the model provided.
    """
    out = []
    for i, seg in enumerate(segments or []):
        s = dict(seg) if isinstance(seg, dict) else {"text": str(seg)}
        s.setdefault("id", i)
        s.setdefault("seek", 0)
        s.setdefault("start", 0.0)
        s.setdefault("end", 0.0)
        s.setdefault("text", "")
        s.setdefault("tokens", [])
        s.setdefault("temperature", 0.0)
        s.setdefault("avg_logprob", 0.0)
        s.setdefault("compression_ratio", 0.0)
        s.setdefault("no_speech_prob", 0.0)
        out.append(s)
    return out


# ── Subtitle formatters ──


def _format_srt(segments: list[dict]) -> str:
    """Format transcription segments as SRT subtitle format."""
    lines = []
    for i, seg in enumerate(segments, 1):
        # Parakeet/NeMo ASR models emit start_time/end_time, Whisper
        # emits start/end. The engine normalizes now, but fall back here too so a
        # raw non-Whisper segment never collapses the whole cue to 00:00:00.
        start = seg.get("start", seg.get("start_time", 0.0))
        end = seg.get("end", seg.get("end_time", 0.0))
        text = seg.get("text", "")
        start_ts = _seconds_to_srt_timestamp(start)
        end_ts = _seconds_to_srt_timestamp(end)
        lines.append(f"{i}")
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def _format_vtt(segments: list[dict]) -> str:
    """Format transcription segments as WebVTT subtitle format."""
    lines = ["WEBVTT", ""]
    for seg in segments:
        # see _format_srt — tolerate Parakeet/NeMo start_time/end_time.
        start = seg.get("start", seg.get("start_time", 0.0))
        end = seg.get("end", seg.get("end_time", 0.0))
        text = seg.get("text", "")
        start_ts = _seconds_to_vtt_timestamp(start)
        end_ts = _seconds_to_vtt_timestamp(end)
        lines.append(f"{start_ts} --> {end_ts}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def _format_timestamp(seconds: float, sep: str) -> str:
    """Format seconds as HH:MM:SS<sep>mmm for SRT (sep=',') / VTT (sep='.').

    Round ONCE to total milliseconds and derive every field from that one
    integer (mirrors the whisper-standard writer). The old code computed each field
    independently with truncation (int((seconds-int(seconds))*1000)), which drifted by
    up to ~1ms and rendered e.g. 5.999999 as "05,999" instead of "06,000" and 12.555 as
    ",554" instead of ",555". Tolerate a None/str segment start (dict.get
    returns None for a null value) instead of 500-ing the whole srt/vtt transcription.
    """
    try:
        seconds = float(seconds or 0.0)
    except (TypeError, ValueError):
        seconds = 0.0
    ms_total = max(0, round(seconds * 1000))
    h, ms_total = divmod(ms_total, 3_600_000)
    m, ms_total = divmod(ms_total, 60_000)
    s, ms = divmod(ms_total, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _seconds_to_srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format HH:MM:SS,mmm."""
    return _format_timestamp(seconds, ",")


def _seconds_to_vtt_timestamp(seconds: float) -> str:
    """Convert seconds to WebVTT timestamp format HH:MM:SS.mmm."""
    return _format_timestamp(seconds, ".")


# ── STS (Speech-to-Speech) Endpoints ──


# Supported STS response formats. "json" (default) returns base64 inside JSON
# envelope; "wav"/"mp3"/"pcm16"/"base64" honour OpenAI-style raw responses.
