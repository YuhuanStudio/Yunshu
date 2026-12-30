"""Chat's audio wire format over the same OmniEngine turn as SSE and realtime."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import time
import wave

import numpy as np
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from .streaming import ClosingStreamingResponse

logger = logging.getLogger(__name__)


async def _conversation(messages: list[dict], temporary: list[str]) -> list[dict]:
    from .routers.omni import _resolve_media

    out = []
    for message in messages:
        parts = message.get("content")
        if isinstance(parts, list):
            converted = []
            for part in parts:
                kind = part.get("type")
                if kind in ("image_url", "audio_url", "video_url"):
                    value = part.get(kind)
                    value = value.get("url") if isinstance(value, dict) else value
                    medium = kind.removesuffix("_url")
                    converted.append(
                        {
                            "type": medium,
                            medium: await _resolve_media(value, medium, temporary),
                        }
                    )
                elif kind == "input_audio":
                    audio = part["input_audio"]
                    path = await _resolve_media(
                        f"data:audio/{audio['format']};base64,{audio['data']}",
                        "audio",
                        temporary,
                    )
                    converted.append({"type": "audio", "audio": path})
                else:
                    converted.append(part)
            parts = converted
        out.append({**message, "content": parts})
    return out


def pcm16(sound) -> bytes:
    samples = np.asarray(sound, dtype=np.float32)
    return bytes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())


def audio_bytes(pcm: bytes, rate: int, format: str) -> bytes:
    if format == "pcm16":
        return pcm
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buf.getvalue()


async def spoken_chat(
    req, request, served, messages, completion_id, *, json_schema=None
) -> ClosingStreamingResponse | JSONResponse:
    from .routers.omni import _cleanup_media, _get_omni_engine

    # These features need the chat parser / grammar loop; refuse them explicitly
    # until that loop can return spoken output too.
    incompatible = [
        name
        for name, value in (
            ("n", req.n != 1),
            ("tools", req.tools),
            ("response_format", json_schema),
            ("logprobs", req.logprobs),
            ("stop", req.stop),
            ("web_search_options", req.web_search_options),
            ("mcp_servers", req.mcp_servers),
            ("prompt_cache_options", req.prompt_cache_options),
        )
        if value
    ]
    if incompatible:
        raise HTTPException(
            400, "Audio output does not support: " + ", ".join(incompatible)
        )
    options = req.audio or {}
    format = options.get("format", "pcm16" if req.stream else "wav")
    if format not in ("pcm16", "wav") or (req.stream and format != "pcm16"):
        raise HTTPException(
            400,
            "Audio format must be pcm16 for streaming, or wav / pcm16 for a complete reply",
        )
    engine = _get_omni_engine(
        request.app.state.registry, served=served, model_id=req.model
    )
    try:
        await engine.aload()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    voice = engine.resolve_speaker(options.get("voice"))
    if voice is None:
        raise HTTPException(
            400,
            f"Unknown voice; valid reference voices: {sorted(engine.valid_speakers)}",
        )
    temporary: list[str] = []
    try:
        conversation = await _conversation(messages, temporary)
    except BaseException:
        _cleanup_media(temporary)
        raise
    created = int(time.time())
    audio_id = "audio_" + completion_id.removeprefix("chatcmpl-")

    def body(delta, finish=None):
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    async def chunks():
        from yunshu_engine.request_tracker import get_request_tracker

        tracker = get_request_tracker()
        cancel = tracker.register(completion_id, req.model).cancel_event
        try:
            async with contextlib.aclosing(
                engine.stream(
                    "",
                    conversation=conversation,
                    speaker=voice,
                    thinker_max_new_tokens=req.effective_max_tokens(),
                    cancel=cancel,
                    cache_store=request.headers.get("x-yunshu-cache-store", "").lower()
                    != "off",
                    sampling={
                        k: getattr(req, k)
                        for k in (
                            "temperature",
                            "top_p",
                            "top_k",
                            "min_p",
                            "seed",
                            "repetition_penalty",
                            "frequency_penalty",
                            "presence_penalty",
                            "logit_bias",
                            "cache_salt",
                        )
                        if getattr(req, k) is not None
                    },
                )
            ) as turn:
                async for chunk in turn:
                    if await request.is_disconnected():
                        return
                    yield chunk
        finally:
            cancel.set()
            tracker.unregister(completion_id)
            _cleanup_media(temporary)

    if req.stream:

        async def stream():
            yield "data: " + json.dumps(body({"role": "assistant"})) + "\n\n"
            try:
                async with contextlib.aclosing(chunks()) as turn:
                    async for chunk in turn:
                        if chunk.kind == "text":
                            delta = {
                                "content": chunk.data,
                                "audio": {"id": audio_id, "transcript": chunk.data},
                            }
                        elif chunk.kind == "audio":
                            delta = {
                                "audio": {
                                    "id": audio_id,
                                    "data": base64.b64encode(
                                        pcm16(chunk.data)
                                    ).decode(),
                                }
                            }
                        else:
                            yield (
                                "data: "
                                + json.dumps(
                                    body({}, chunk.data.get("finish_reason", "stop"))
                                )
                                + "\n\n"
                            )
                            if req.stream_options and req.stream_options.include_usage:
                                yield (
                                    "data: "
                                    + json.dumps(
                                        {
                                            **body({}),
                                            "choices": [],
                                            "usage": chunk.data.get("usage", {}),
                                        }
                                    )
                                    + "\n\n"
                                )
                            continue
                        yield (
                            "data: "
                            + json.dumps(body(delta), ensure_ascii=False)
                            + "\n\n"
                        )
            except Exception as exc:
                from .wire.errors import openai_error_sse

                logger.error("Spoken reply failed: %s", exc, exc_info=True)
                yield openai_error_sse(exc)
            yield "data: [DONE]\n\n"

        return ClosingStreamingResponse(stream(), media_type="text/event-stream")
    text, pcm, finish, usage = [], [], "stop", {}
    async with contextlib.aclosing(chunks()) as turn:
        async for chunk in turn:
            if chunk.kind == "text":
                text.append(chunk.data)
            elif chunk.kind == "audio":
                pcm.append(pcm16(chunk.data))
            else:
                finish = chunk.data.get("finish_reason", "stop")
                usage = chunk.data.get("usage", {})
    transcript = "".join(text)
    return JSONResponse(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "usage": usage,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {
                        "role": "assistant",
                        "content": transcript,
                        "audio": {
                            "id": audio_id,
                            "expires_at": created + 3600,
                            "data": base64.b64encode(
                                audio_bytes(b"".join(pcm), engine.sample_rate, format)
                            ).decode(),
                            "transcript": transcript,
                        },
                    },
                }
            ],
        }
    )
