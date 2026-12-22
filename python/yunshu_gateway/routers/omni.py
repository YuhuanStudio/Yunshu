"""Omni voice router — exposes OmniEngine (native Qwen3-Omni Thinker+Talker)
as a streaming SSE endpoint.

POST /v1/omni/speech/stream  →  text (+ optional image/audio) in,
SSE stream of {text deltas, audio chunks @24kHz, done-stats} out.

This is the forward differentiation: native speech-in/speech-out from ONE
unified omni model, not an ASR→LLM→TTS cascade. No other MLX server exposes
Qwen3-Omni's Talker audio-out.

Config: when the served model is itself an omni model (has a Talker), the voice
path reuses it — no extra config, no second copy in memory. To point the voice
path at a *different* model than the one served for text, set YUNSHU_OMNI_MODEL.
With no speakable model available the endpoint returns 503 (no placeholder audio).
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import tempfile
import threading
from contextlib import suppress
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlparse

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from yunshu_engine import settings
from yunshu_engine.paths import confine_local_media
from yunshu_gateway.auth_guard import check_permission as _check_permission
from yunshu_gateway.x_yunshu import CACHE_STORE_HEADER, cache_store_off

if TYPE_CHECKING:
    from ..registry import EngineRegistry

logger = logging.getLogger(__name__)
router = APIRouter(tags=["omni"])

# Multimodal-input media (image/audio) for the omni endpoint may arrive as a local
# path, a data: URI, or an http(s) URL. URL/base64 media is decoded to a temp file
# (cleaned up after the stream). Cap the size to bound memory / abuse.
_MEDIA_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB
_MEDIA_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
    "audio/webm": ".webm",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
}


def _media_ext(mime: str, kind: str) -> str:
    default = {"image": ".png", "video": ".mp4"}.get(kind, ".wav")
    return _MEDIA_EXT.get((mime or "").lower(), default)


def _write_temp_media(raw: bytes, ext: str, tmp: list[str]) -> str:
    if len(raw) > _MEDIA_MAX_BYTES:
        raise HTTPException(status_code=413, detail="media exceeds 64 MiB limit")
    fd, path = tempfile.mkstemp(suffix=ext, prefix="yunshu_omni_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
    except Exception:
        with suppress(OSError):
            os.unlink(path)
        raise
    tmp.append(path)
    return path


async def _download_media(url: str, kind: str, tmp: list[str]) -> str:
    """Fetch http(s) media into a temp file through the network policy (every hop resolved,
    checked against private ranges and pinned, redirects re-checked, one deadline, byte cap)."""
    from yunshu_engine import netguard

    suffix = os.path.splitext(urlparse(url).path)[1].lower()
    ext = suffix if suffix in _MEDIA_EXT.values() else _media_ext("", kind)
    fd, path = tempfile.mkstemp(suffix=ext, prefix="yunshu_omni_")
    os.close(fd)
    tmp.append(path)
    info: dict = {}
    try:
        await netguard.download_to_file(
            url,
            path,
            max_bytes=_MEDIA_MAX_BYTES,
            timeout=20,
            allow_private=False,
            headers={"User-Agent": "Yunshu/omni"},
            info=info,
        )
        # the response's Content-Type decides the suffix (a signed / CDN URL often has none)
        typed = _MEDIA_EXT.get(info.get("content_type", ""))
        if typed and typed != ext:
            final = os.path.splitext(path)[0] + typed
            os.replace(path, final)
            tmp[tmp.index(path)] = final
            path = final
    except ValueError as e:
        status = 413 if "size limit" in str(e) else 400
        raise HTTPException(
            status_code=status, detail=f"cannot fetch {kind}: {e}"
        ) from e
    return path


async def _resolve_media(value: str | None, kind: str, tmp: list[str]) -> str | None:
    """Resolve an image/audio reference to a local file path.

    Accepts a local path (unchanged), a ``data:`` URI, or an ``http(s)`` URL.
    Decoded/downloaded bytes are written to a temp file (recorded in ``tmp`` for
    cleanup after the stream). Bad input raises a clean HTTP 4xx before streaming.
    """
    if not value:
        return value
    v = value.strip()
    if v.startswith("data:"):
        # data:[<mime>][;base64],<payload>
        header, _, payload = v[5:].partition(",")
        if not payload or "base64" not in header:
            raise HTTPException(
                status_code=400, detail=f"{kind} data URI must be base64-encoded"
            )
        try:
            raw = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as e:
            raise HTTPException(
                status_code=400, detail=f"invalid base64 in {kind} data URI"
            ) from e
        return _write_temp_media(raw, _media_ext(header.split(";")[0], kind), tmp)
    if urlparse(v).scheme in ("http", "https"):
        return await _download_media(v, kind, tmp)
    # Plain base64 (no data: prefix) is ambiguous vs a path — require the data: URI
    # form for inline media. Otherwise it is a local file: the same rule as every other media field
    # (only under YUNSHU_MEDIA_DIR unless YUNSHU_ALLOW_LOCAL_FILES), so an open server cannot be made to read
    # a host file through image_path / audio_path / video_path.
    try:
        return confine_local_media(v.removeprefix("file://"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _cleanup_media(tmp: list[str]) -> None:
    for p in tmp:
        with suppress(OSError):
            os.unlink(p)


AUDIO_SAMPLE_RATE = 24000  # Qwen3-Omni Talker output

# Module-level singleton (single consumer; one resident omni model).
_omni_engine = None


def _shared_speakable_model(registry: EngineRegistry):
    """If the gateway's served model is loaded AND has a Talker, return its
    ``(model, processor)`` so the voice path can reuse it — one omni model, two
    endpoints, no second copy in memory. Returns None otherwise.

    For an omni model the served engine is an Engine that loaded the full model
    (Talker included) via the same ``mlx_vlm.load`` OmniEngine would use, so the
    object is directly reusable."""
    try:
        eng = registry.get_engine()
    except Exception:  # noqa: BLE001 - no/By-name engine → no reuse, fall through
        return None
    if eng is None:
        return None
    model = getattr(eng, "_model", None)
    processor = getattr(eng, "_processor", None)
    if (
        model is not None
        and processor is not None
        and getattr(model, "has_talker", False)
    ):
        return model, processor
    return None


def _shared_runner(registry: EngineRegistry):
    """The served engine's round-driver runner (the omni Thinker row runs there), or None."""
    try:
        return getattr(registry.get_engine(), "_batch_runner", None)
    except Exception:  # noqa: BLE001 - no engine: the stream path
        return None


def _served_suppress_ids(engine) -> list[int] | None:
    """The served engine's default suppress ids (None: the omni engine asks for itself)."""
    getter = getattr(engine, "_generation_suppress_ids", None)
    return list(getter() or []) if callable(getter) else None


def _get_omni_engine(registry: EngineRegistry):
    global _omni_engine
    if _omni_engine is None:
        from yunshu_engine.omni_engine import OmniEngine

        # Prefer reusing the already-served model (no second copy). Fall back to a
        # separately-configured YUNSHU_OMNI_MODEL only when the served model can't
        # speak (e.g. a text-only main model + a dedicated omni model).
        shared = _shared_speakable_model(registry)
        path = settings.get("YUNSHU_OMNI_MODEL")
        if shared is not None:
            model, processor = shared
            _omni_engine = OmniEngine(
                model=model,
                processor=processor,
                runner=_shared_runner(registry),
                suppress_ids=_served_suppress_ids(registry.get_engine()),
            )
        elif path:
            _omni_engine = OmniEngine(path)
        else:
            raise HTTPException(
                status_code=503,
                detail="No omni model available. Serve a Thinker+Talker model "
                "(e.g. mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit), or set "
                "YUNSHU_OMNI_MODEL to a separate one.",
            )
    return _omni_engine


async def preload_and_warmup(registry: EngineRegistry) -> None:
    """Boot-time hook: compile the Talker kernels now so the first voice request is
    warm (~4s) instead of cold (~30s). Runs whenever a speakable model is available
    — the served model itself (reuse) or a separate YUNSHU_OMNI_MODEL. Opt out with
    YUNSHU_OMNI_PRELOAD=0. Best-effort — failures are logged, not fatal."""
    if not settings.get_bool("YUNSHU_OMNI_PRELOAD"):
        return
    if not (settings.get("YUNSHU_OMNI_MODEL") or _shared_speakable_model(registry)):
        return
    try:
        eng = _get_omni_engine(registry)
        logger.info("Preloading omni model (warmup at boot)…")
        await eng.warmup()
    except Exception:  # noqa: BLE001
        logger.warning(
            "Omni preload/warmup failed (first request will be cold)", exc_info=True
        )


class OmniHistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=8000)


class OmniSpeechRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    speaker: str | None = None  # Ethan | Chelsie | Aiden | ...
    thinker_max_new_tokens: int | None = Field(default=None, ge=0, le=512)
    # Earlier turns of the conversation (text), oldest first; the Thinker prefills them (prefix cache) before this turn.
    history: list[OmniHistoryTurn] | None = Field(default=None, max_length=64)
    # The Thinker row's own sampler (greedy when temperature is absent or 0); Talker audio follows the sampled text.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int | None = None
    # Multimodal INPUT: a local file path, a data: URI (base64), or an http(s) URL.
    image_path: str | None = None
    audio_path: str | None = None
    video_path: str | None = None

    def sampling(self) -> dict[str, float | int]:
        """The Thinker sampler the request asked for (only the fields it set)."""
        got = {
            k: getattr(self, k)
            for k in ("temperature", "top_p", "top_k", "min_p", "seed")
        }
        return {k: v for k, v in got.items() if v is not None}


def _pcm16_b64(wav_f32: np.ndarray) -> str:
    """float32 [-1,1] mono → int16 little-endian PCM → base64 (for SSE)."""
    clipped = np.clip(wav_f32, -1.0, 1.0)
    return base64.b64encode((clipped * 32767.0).astype("<i2").tobytes()).decode("ascii")


@router.post("/v1/omni/speech/stream")
async def omni_speech_stream(
    req: OmniSpeechRequest, request: Request
) -> StreamingResponse:
    """Stream native Thinker text + Talker audio as SSE.

    Events: ``{"type":"text","delta":"..."}``, ``{"type":"audio","delta":"<b64 pcm16>","sr":24000}``,
    ``{"type":"done",...}``, then ``data: [DONE]``.
    """
    _check_permission(request, "can_infer")
    eng = _get_omni_engine(request.app.state.registry)

    # Validate the requested voice up front (before the stream opens) so an
    # unknown speaker returns a clean 400 with the valid set — not a silent
    # wrong-voice fallback, and not a 500 buried in the SSE error event.
    if req.speaker is not None and eng.resolve_speaker(req.speaker) is None:
        from yunshu_engine.omni_engine import voice_alias_names

        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown speaker '{req.speaker}'. Valid speakers: "
                f"{sorted(eng.valid_speakers)}; aliases: {voice_alias_names()}"
            ),
        )

    # Resolve multimodal inputs (data:/URL → temp file) BEFORE the stream opens so
    # bad media returns a clean HTTP 4xx, not a buried SSE error. Temp files are
    # cleaned after the stream completes.
    _tmp: list[str] = []
    try:
        image_path = await _resolve_media(req.image_path, "image", _tmp)
        audio_path = await _resolve_media(req.audio_path, "audio", _tmp)
        video_path = await _resolve_media(req.video_path, "video", _tmp)
    except HTTPException:
        _cleanup_media(_tmp)
        raise
    except Exception as e:  # noqa: BLE001 — network/decoding failure → clean 400
        _cleanup_media(_tmp)
        raise HTTPException(
            status_code=400, detail=f"could not load input media: {e}"
        ) from e

    cancel = threading.Event()

    async def sse():
        try:
            async for ch in eng.stream(
                req.text,
                image_path=image_path,
                audio_path=audio_path,
                video_path=video_path,
                speaker=req.speaker,
                thinker_max_new_tokens=req.thinker_max_new_tokens,
                history=[t.model_dump() for t in req.history or ()],
                sampling=req.sampling(),
                cancel=cancel,
                cache_store=not cache_store_off(
                    request.headers.get(CACHE_STORE_HEADER)
                ),
            ):
                if ch.kind == "text":
                    yield _sse({"type": "text", "delta": ch.data})
                elif ch.kind == "audio":
                    yield _sse(
                        {
                            "type": "audio",
                            "delta": _pcm16_b64(ch.data),
                            "sr": eng.sample_rate,
                        }
                    )
                elif ch.kind == "done":
                    yield _sse({"type": "done", **ch.data})
            yield b"data: [DONE]\n\n"
        except Exception as e:  # noqa: BLE001
            logger.exception("omni speech stream failed")
            yield _sse({"type": "error", "message": str(e)})
        finally:
            # a client disconnect closes this generator: stop the GPU work too
            cancel.set()
            _cleanup_media(_tmp)

    return StreamingResponse(sse(), media_type="text/event-stream")


def _sse(obj: dict) -> bytes:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()
