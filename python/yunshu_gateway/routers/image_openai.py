"""OpenAI's picture fields on /v1/images/generations and /edits (openai-python 3.68 ``image_generate_params``): what
takes effect, what is refused and why, the output formats and the streaming events.

A field either does something or is a 400 that names it. The one exception is the caller's identifier (``user``,
``safety_identifier``), which OpenAI uses for abuse monitoring: this server has none."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException

# quality -> a multiple of the model's own step count (when the request names no step count of its own)
_QUALITY_STEPS = {
    "low": 0.5,
    "medium": 1.0,
    "standard": 1.0,
    "auto": 1.0,
    "high": 1.5,
    "hd": 1.5,
    "xhigh": 2.0,
    "max": 2.0,
}
# fields of OpenAI's that nothing here can do
_REFUSED = (
    "style",
    "input_fidelity",
    "complexity",
    "frame_count",
    "frame_duration_ms",
    "markup",
    "svg",
)


def _refuse(field: str, why: str) -> HTTPException:
    return HTTPException(status_code=400, detail=f"{field}: {why}")


@dataclass(frozen=True)
class Options:
    format: str
    compression: int
    steps: int
    partial_images: int
    quality: str
    background: str


def options(req: Any, engine: Any, model: str) -> Options:
    """What the request asks of the picture, checked against what ``engine`` can do (400 otherwise)."""
    for name in _REFUSED:
        if getattr(req, name, None) is not None:
            raise _refuse(name, f"{model} has no such control: leave it out")
    moderation = getattr(req, "moderation", None)
    if moderation not in (None, "auto", "low"):
        raise _refuse("moderation", "'auto' or 'low' (this server filters nothing)")
    fmt = req.output_format or "png"
    if fmt not in ("png", "jpeg", "webp"):
        raise _refuse("output_format", f"'png', 'jpeg' or 'webp', not '{fmt}'")
    compression = req.output_compression
    if compression is not None:
        if fmt == "png":
            raise _refuse("output_compression", "only for jpeg and webp")
        if not 0 <= compression <= 100:
            raise _refuse("output_compression", "0 to 100")
    background = req.background or "auto"
    if background == "transparent":
        if not getattr(engine, "supports_transparency", False):
            raise _refuse("background", f"{model} cannot make a transparent background")
        if fmt == "jpeg":
            raise _refuse("background", "jpeg has no transparency: use png or webp")
    quality = req.quality or "auto"
    if quality not in _QUALITY_STEPS:
        raise _refuse("quality", f"one of {', '.join(_QUALITY_STEPS)}")
    default = int(getattr(engine, "default_steps", 4))
    steps = req.num_inference_steps or min(
        100, max(1, math.ceil(default * _QUALITY_STEPS[quality]))
    )
    partial = req.partial_images or 0
    if not 0 <= partial <= 3:
        raise _refuse("partial_images", "0 to 3")
    if partial and not req.stream:
        raise _refuse("partial_images", "only with stream=true")
    if partial and not getattr(engine, "supports_streaming", False):
        raise _refuse("partial_images", f"{model} has no halfway-picture decoder")
    if req.stream and req.n != 1:
        raise _refuse("n", "one picture per stream")
    return Options(
        fmt,
        100 if compression is None else compression,
        steps,
        partial,
        quality,
        background,
    )


def encode(png: bytes, opts: Options) -> bytes:
    """The engine's PNG in the format asked for (``output_compression`` is the encoder's quality, 100 = best)."""
    if opts.format == "png":
        return png
    from PIL import Image

    # the recipe the engine wrote into the PNG has to travel with the picture, so it moves to EXIF: JPEG and
    # WEBP have no text chunks. Off unless the picture was made with one (see yunshu_engine.image_metadata).
    from yunshu_engine.image_metadata import exif

    comment = exif(png)
    keep = {} if comment is None else {"exif": comment}

    with Image.open(io.BytesIO(png)) as image:
        out = io.BytesIO()
        if opts.format == "jpeg":
            if image.mode != "RGB":
                flat = Image.new("RGB", image.size, (255, 255, 255))
                rgba = image.convert("RGBA")
                flat.paste(rgba, mask=rgba.getchannel("A"))
                image = flat
            image.save(out, "JPEG", quality=max(1, opts.compression), **keep)
        else:
            image.save(out, "WEBP", quality=opts.compression, **keep)
        return out.getvalue()


_B64_PIECE = (
    3 << 19
)  # bytes encoded in one call, a multiple of 3: under 2 ms with the interpreter lock


def b64(data: bytes) -> str:
    """base64 in pieces: one call over a large picture keeps every other thread waiting."""
    view = memoryview(data)
    return b"".join(
        base64.b64encode(view[i : i + _B64_PIECE])
        for i in range(0, len(view), _B64_PIECE)
    ).decode("ascii")


async def encoded(png: bytes, opts: Options) -> str:
    """``encode`` and base64, off the event loop."""
    return await asyncio.to_thread(lambda: b64(encode(png, opts)))


def auto_size(image: bytes, low: int, high: int, step: int) -> str:
    """``size="auto"`` of an edit: the source picture's size, on the grid the route takes."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(image)) as picture:
            sides = picture.size
    except (UnidentifiedImageError, OSError):
        return "1024x1024"
    scale = min(1.0, high / max(sides))
    fitted = (min(high, max(low, round(s * scale / step) * step)) for s in sides)
    return "{}x{}".format(*fitted)


def event(kind: str, png: bytes, opts: Options, size: str, **extra: Any) -> bytes:
    """One server-sent event in OpenAI's shape (``image_generation.partial_image``, ``image_edit.completed`` ...).

    Call it off the event loop: it converts the picture."""
    body = {
        "type": kind,
        "created_at": int(time.time()),
        "size": size,
        "quality": opts.quality if opts.quality not in ("hd", "standard") else "auto",
        "background": "transparent" if opts.background == "transparent" else "opaque",
        "output_format": opts.format,
        **extra,
    }
    # the picture is put in by hand: json.dumps would go through it once more, with the lock held
    head = json.dumps(body)[:-1]
    picture = b64(encode(png, opts))
    return f'event: {kind}\ndata: {head}, "b64_json": "{picture}"}}\n\n'.encode()


def failed(message: str) -> bytes:
    body = {
        "type": "error",
        "error": {"type": "server_error", "message": message},
    }
    return f"event: error\ndata: {json.dumps(body)}\n\n".encode()


async def stream_events(
    prefix: str,
    opts: Options,
    size: str,
    final: Callable[[], Awaitable[bytes | None]],
    previews: Callable[[], AsyncIterator[dict]] | None = None,
) -> AsyncIterator[bytes]:
    """``<prefix>.partial_image`` events while the picture is made (only a model that decodes previews), then
    ``<prefix>.completed``. OpenAI allows fewer partial images than asked for."""
    sent = 0
    if previews is not None and opts.partial_images:
        async for chunk in previews():
            picture = chunk.get("image")
            if chunk.get("is_final") and picture:
                yield await asyncio.to_thread(
                    event, f"{prefix}.completed", picture, opts, size
                )
                return
            if picture and sent < opts.partial_images:
                yield await asyncio.to_thread(
                    event,
                    f"{prefix}.partial_image",
                    picture,
                    opts,
                    size,
                    partial_image_index=sent,
                )
                sent += 1
        return
    picture = await final()
    if picture:
        yield await asyncio.to_thread(event, f"{prefix}.completed", picture, opts, size)
