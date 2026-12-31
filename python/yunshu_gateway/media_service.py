"""Media for a caller that is not one of the media routes (the built-in picture tool, the MCP server).

The one place such a caller meets the engines: it loads a picture model when none is loaded, makes the engine take the
picture to change, and says why nothing was drawn.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import secrets
import threading
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException

from yunshu_engine.arch.formats.picture_families import family_for_path

logger = logging.getLogger(__name__)


@dataclass
class Drawn:
    png: bytes
    edited: bool = False
    #: the model changes what the prompt says; an image-to-image model only redraws from the picture
    follows_instructions: bool = True


class PictureError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def latest_picture(items: Any) -> bytes | None:
    """The newest picture of a conversation in Responses input items: an ``input_image`` sent as data, or the result of
    an earlier ``image_generation_call``. A picture given by address is not fetched."""
    for item in reversed(list(items or ())):
        item = item.model_dump() if hasattr(item, "model_dump") else item
        if not isinstance(item, dict):
            continue
        if item.get("type") == "image_generation_call" and item.get("result"):
            return _decode(item["result"])
        content = item.get("content")
        for part in reversed(content if isinstance(content, list) else []):
            if isinstance(part, dict) and part.get("type") == "input_image":
                url = part.get("image_url")
                url = url.get("url") if isinstance(url, dict) else url
                if isinstance(url, str) and url.startswith("data:"):
                    return _decode(url.partition(",")[2])
    return None


def _decode(data: str) -> bytes | None:
    try:
        return base64.b64decode(data, validate=False)
    except ValueError:
        return None


def _upscales(model_path: str) -> bool:
    """What the folder says it is: an upscaler draws nothing from words, so it is not loaded to find that out."""
    try:
        family = family_for_path(model_path)
    except ValueError:
        return False  # loading it says what is wrong with the folder
    return family is not None and family.operation == "upscale"


async def _engines(registry: Any, model: str | None):
    """The picture engines that may serve: a loaded one first, else the registered ones as they load."""
    from .routers._api_common import load_media_engine
    from .routers.images import _select_image_engine

    manager = registry.model_manager
    loaded = _select_image_engine(registry, manager, model)
    if loaded is not None:
        yield loaded
    if manager is None:
        return
    if not model:
        # the first loaded one may be an upscaler: another loaded one can still draw
        for e in manager.list_entries():
            if (
                e.model_type.name == "IMAGE_GEN"
                and e.is_loaded
                and e.engine is not loaded
                and not _upscales(e.model_path)
            ):
                yield e.engine
    names = sorted(
        e.model_id
        for e in manager.list_entries()
        if e.model_type.name == "IMAGE_GEN"
        and not e.is_loaded
        and not _upscales(e.model_path)
    )
    if model:
        requested = next((n for n in names if n.lower() == model.lower()), None)
        if requested is None:
            return
        names = [requested]
    for name in names:
        engine = await load_media_engine(manager, name)
        if engine is not None:
            yield engine


async def draw(
    registry: Any,
    *,
    prompt: str,
    width: int,
    height: int,
    model: str | None = None,
    source: bytes | None = None,
    mask: str | None = None,
    background: str = "auto",
    steps: int | None = None,
    seed: int | None = None,
) -> Drawn:
    """A PNG from ``prompt``, or from ``source`` changed by it. Raises ``PictureError`` with the reason."""
    cancel = threading.Event()
    try:
        engine = None
        async for found in _engines(registry, model):
            if getattr(found, "edit_mode", "") != "upscale":
                engine = found
                break
        if engine is None:
            raise PictureError(
                "no_image_model",
                "no picture model is loaded or installed; install one under Models",
            )
        seed = secrets.randbits(31) if seed is None else seed
        steps = steps or getattr(engine, "default_steps", 4)
        if source is None:
            png = await engine.generate_image(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                seed=seed,
                background=background,
                cancel_event=cancel,
            )
            return Drawn(png)
        from .routers.images import ImageEditsRequest, _edit_args

        fields: dict[str, Any] = {
            "image": base64.b64encode(source).decode("ascii"),
            "prompt": prompt,
            "background": background,
        }
        if mask:
            fields["mask"] = mask.partition(",")[2] if "," in mask else mask
        req = ImageEditsRequest(**fields)
        args = _edit_args(
            engine,
            req,
            source,
            width,
            height,
            steps,
            seed,
        )
        if req.mask:
            args["mask"] = _decode(req.mask)
        result = await engine.generate(**args, cancel_event=cancel)
        png = result[0] if isinstance(result, list) else result
        return Drawn(
            png,
            edited=True,
            follows_instructions=getattr(engine, "edit_mode", "") == "instruction",
        )
    except asyncio.CancelledError:
        cancel.set()  # the drawing stops with the request that asked for it
        raise
    except PictureError:
        raise
    except HTTPException as exc:
        code = "insufficient_memory" if exc.status_code == 507 else "unavailable"
        raise PictureError(code, str(exc.detail)) from exc
    except MemoryError as exc:
        raise PictureError(
            "insufficient_memory", str(exc) or "not enough memory to draw"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - the reason reaches the caller
        logger.warning("drawing failed", exc_info=True)
        raise PictureError("generation_failed", f"{type(exc).__name__}: {exc}") from exc
