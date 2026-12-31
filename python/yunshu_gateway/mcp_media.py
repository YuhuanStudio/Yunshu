"""The media tools of our MCP server: draw, change a picture, speak, transcribe, read the text of a picture.

Drawing goes through ``media_service``; transcription and OCR are asked of the server's own HTTP routes in process,
with the caller's credential, so a model is loaded, limits and cancellation hold, exactly as for an API client.
"""

from __future__ import annotations

import base64
import binascii
from contextvars import ContextVar
from typing import Any

import httpx

from .media_service import PictureError, draw
from .security import outward

#: (app, credential headers) of the MCP request being answered
CALLER: ContextVar[tuple[Any, dict[str, str]] | None] = ContextVar(
    "mcp_caller", default=None
)

_DATA = {"type": "string", "description": "The file's bytes, base64."}
_MODEL = {"type": "string", "description": "A served model. Omitted: one is chosen."}
_SIZE = {"type": "integer", "default": 1024}

TOOLS: list[dict] = [
    {
        "name": "edit_image",
        "title": "Change a picture",
        "description": "Change a picture as the prompt says. An image-to-image model only redraws from it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image": _DATA,
                "prompt": {"type": "string"},
                "mask": {**_DATA, "description": "PNG whose transparent areas are edited, base64."},
                "width": _SIZE,
                "height": _SIZE,
                "model": _MODEL,
            },
            "required": ["image", "prompt"],
        },
    },
    {
        "name": "transcribe_audio",
        "title": "Transcribe audio",
        "description": "The words spoken in an audio or video file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio": _DATA,
                "format": {"type": "string", "default": "wav", "description": "File type: wav, mp3, m4a, mp4..."},
                "language": {"type": "string", "description": "ISO code. Omitted: detected."},
                "model": _MODEL,
            },
            "required": ["audio"],
        },
    },
    {
        "name": "read_image_text",
        "title": "Read text in a picture",
        "description": "OCR: the text of a picture of a page, a screen or a sign.",
        "inputSchema": {
            "type": "object",
            "properties": {"image": _DATA, "model": _MODEL},
            "required": ["image"],
        },
    },
]  # fmt: skip


class ToolError(Exception):
    """A tool's own failure, said to the model (MCP ``isError``)."""


class ArgumentError(Exception):
    """An argument is missing or unreadable (JSON-RPC invalid params)."""


def _bytes(args: dict, key: str) -> bytes:
    data = args.get(key)
    if not isinstance(data, str) or not data:
        raise ArgumentError(f"Missing '{key}' parameter (base64)")
    if data.startswith("data:"):
        data = data.partition(",")[2]
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ArgumentError(f"'{key}' is not base64") from None


def model_of_kind(registry: Any, kind: str) -> str:
    """A model that does ``kind`` ("ASR", "TTS", "OCR"): a loaded one, else an installed one; "" when none."""
    manager = registry.model_manager
    if manager is None:
        return ""
    entries = sorted(
        (e for e in manager.list_entries() if e.model_type.name == kind),
        key=lambda e: (not e.is_loaded, e.model_id),
    )
    return entries[0].model_id if entries else ""


async def _post(path: str, **request: Any) -> dict:
    caller = CALLER.get()
    if caller is None or caller[0] is None:
        raise ToolError("this tool needs the server's HTTP request")
    app, headers = caller
    from .security.principal import INTERNAL_HEADER, INTERNAL_SECRET

    # The outer MCP request already holds this key's slot and request count. Authenticate the
    # same caller again, but use the existing in-process convention to avoid admitting it twice.
    headers = {**headers, INTERNAL_HEADER: INTERNAL_SECRET}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=outward.IN_PROCESS),
        base_url="http://yunshu.internal",
        timeout=None,
    ) as client:
        response = await client.post(path, headers=headers, **request)
    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.status_code != 200:
        error = body.get("error") if isinstance(body, dict) else None
        why = error.get("message") if isinstance(error, dict) else None
        raise ToolError(why or f"the request was refused ({response.status_code})")
    return dict(body)


async def edit_image(registry: Any, args: dict) -> list[dict]:
    source = _bytes(args, "image")
    prompt = args.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ArgumentError("Missing 'prompt' parameter")
    width, height = args.get("width", 1024), args.get("height", 1024)
    if not all(isinstance(v, int) and 64 <= v <= 2048 for v in (width, height)):
        raise ArgumentError("width and height: integers from 64 to 2048")
    try:
        drawn = await draw(
            registry,
            prompt=prompt.strip(),
            width=width,
            height=height,
            model=args.get("model"),
            source=source,
            mask=args.get("mask"),
        )
    except PictureError as e:
        raise ToolError(e.message) from e
    said = "Changed the picture."
    if not drawn.follows_instructions:
        said = "Redrawn from the picture; this model may not have made the change asked for."
    return [
        {"type": "image", "data": base64.b64encode(drawn.png).decode("ascii"), "mimeType": "image/png"},
        {"type": "text", "text": said},
    ]  # fmt: skip


async def transcribe_audio(registry: Any, args: dict) -> list[dict]:
    audio = _bytes(args, "audio")
    suffix = str(args.get("format") or "wav").lower().lstrip(".")
    if not suffix.isalnum() or len(suffix) > 5:
        raise ArgumentError("format: a file type such as wav or mp3")
    form = {"model": args.get("model") or model_of_kind(registry, "ASR")}
    if args.get("language"):
        form["language"] = str(args["language"])
    if not form["model"]:
        raise ToolError("no speech-to-text model is installed")
    body = await _post(
        "/v1/audio/transcriptions",
        data=form,
        files={"file": (f"audio.{suffix}", audio)},
    )
    return [{"type": "text", "text": str(body.get("text", ""))}]


async def read_image_text(registry: Any, args: dict) -> list[dict]:
    image = _bytes(args, "image")
    body = await _post(
        "/v1/ocr",
        data={"model": args.get("model") or model_of_kind(registry, "OCR")},
        files={"file": ("image.png", image)},
    )
    return [{"type": "text", "text": str(body.get("text", ""))}]


HANDLERS = {
    "edit_image": edit_image,
    "transcribe_audio": transcribe_audio,
    "read_image_text": read_image_text,
}
