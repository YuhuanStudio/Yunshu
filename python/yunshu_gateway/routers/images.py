from __future__ import annotations

"""OpenAI Images API compatible router — image generation endpoint."""

import asyncio
import base64
import contextlib
import json
import logging
import time
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from yunshu_engine.media_facts import IMAGE_SIDE_MAX, IMAGE_SIDE_MIN, IMAGE_SIDE_STEP

from ..large_body import LargeBodyRoute
from ..model_guards import wrong_modality_detail
from ..streaming import run_with_disconnect_guard  # non-streaming cancel
from . import image_openai
from ._limits import require_text

if TYPE_CHECKING:
    from ..registry import EngineRegistry
from ._api_common import load_media_engine

logger = logging.getLogger(__name__)

router = APIRouter(tags=["images"], route_class=LargeBodyRoute)

MAX_IMAGE_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


def _rand_seed() -> int:
    """A distinct random seed for an image when the request supplied no seed, so n>1
    yields DIFFERENT images. : the old `else None` made every image fall to
    the engine's hardcoded default seed (42) → N byte-identical images."""
    import secrets

    return secrets.randbits(48)


def _decode_image_b64(data: str) -> bytes:
    """Decode a base64 image, stripping any data URL prefix (data:image/png;base64,...)."""

    if isinstance(data, str) and data.startswith("data:"):
        comma = data.find(",")
        if comma >= 0:
            data = data[comma + 1 :]
    return base64.b64decode(data, validate=True)


def _select_image_engine(registry: EngineRegistry, manager, model):
    """Select the loaded ImageGenEngine whose model_id matches `model`.

     the img2img-family routes (variation/edit/inpaint/
    controlnet/depth) and the t2i fallbacks grabbed the FIRST loaded image engine, ignoring
    req.model. With ≥2 image models loaded that served the WRONG model.
    Match by model_id. Fall back to the lone loaded engine when (a) `model` is empty, or
    (b) `model` was given but unmatched AND exactly one image engine is loaded.

    case (b) restores single-model deployments. req.model defaults to a hardcoded
    "Z-Image-Turbo-mflux-4bit" on every image route, so an operator who loaded their image
    model under any other id (a custom alias, or a different model) and a client that omits
    `model` would 404 under the strict match even though exactly one image model is
    loaded and unambiguous. The wrong-model protection only matters when ≥2 are loaded
    (where a sole-fallback can't apply).
    """
    from yunshu_engine.image_engine import ImageGenEngine

    # Single-model mode: the served model is the global engine (no model_manager
    # entry exists), so check it first — mirrors the video/chat/omni resolution.
    # registry.get_engine() is None in multi-model mode, so this only fires for `serve -m`.
    try:
        _global = registry.get_engine()
        if isinstance(_global, ImageGenEngine):
            return _global
    except Exception:
        pass

    if manager is None:
        return None

    first = None
    n_loaded = 0
    ml = model.lower() if model else ""
    for entry in manager.list_entries():
        if not (
            entry.is_loaded
            and isinstance(getattr(entry, "engine", None), ImageGenEngine)
        ):
            continue
        n_loaded += 1
        if first is None:
            first = entry.engine
        if ml and (entry.model_id == model or entry.model_id.lower() == ml):
            return entry.engine
    if not ml:
        return first  # no model requested → first-of-type (legacy default)
    # model requested but unmatched. Serve the lone loaded engine ONLY when the requested id
    # is NOT itself a registered model — i.e. the "operator loaded their image model under a
    # custom alias and the client sent the hardcoded default" case. When the client names a
    # REAL registered model, return None so the caller loads THAT one; never silently serve a
    # different, already-loaded image engine (e.g. one a mis-routed request left resident) in
    # its place, which would generate from the WRONG model.
    if n_loaded == 1 and not any(
        e.model_id == model or e.model_id.lower() == ml for e in manager.list_entries()
    ):
        return first
    return None


def _register_image_cancel(model):
    """Register a non-streaming image request with the request tracker and
    return (cancel_event, tracker, id). The cancel keystone — the
    non-streaming edit/variation/inpaint routes never had it; only the streaming generate
    path did. Best-effort: returns (None, None, id) if the tracker is unavailable."""
    import uuid as _uuid

    _id = f"img-{_uuid.uuid4().hex[:24]}"
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        _tracker = get_request_tracker()
        return _tracker.register(_id, model or "image").cancel_event, _tracker, _id
    except Exception:
        return None, None, _id


def _unregister_image_cancel(tracker, _id) -> None:
    if tracker is not None:
        with contextlib.suppress(Exception):
            tracker.unregister(_id)


def _picture_stream(
    request: Request,
    prefix: str,
    model: str,
    opts: image_openai.Options,
    size: str,
    final,
    previews=None,
) -> StreamingResponse:
    """OpenAI's picture events, cancelled with the client."""
    cancel, tracker, ident = _register_image_cancel(model)

    async def events():
        try:
            async for chunk in image_openai.stream_events(
                prefix,
                opts,
                size,
                lambda: final(cancel),
                (lambda: previews(cancel)) if previews else None,
            ):
                if await request.is_disconnected():
                    if cancel is not None:
                        cancel.set()
                    return
                yield chunk
        except MemoryError:
            yield image_openai.failed("Out of GPU memory")
        except (ValueError, NotImplementedError) as e:
            yield image_openai.failed(str(e))
        except Exception as e:  # noqa: BLE001 - said in the stream, logged here
            logger.error("Image stream error: %s", e, exc_info=True)
            yield image_openai.failed("Image generation failed")
        finally:
            _unregister_image_cancel(tracker, ident)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


_STRENGTH = AliasChoices("denoise_strength", "strength")


class ImageGenerateRequest(BaseModel):
    # a field that is not one of these is a 400 that names it, never a picture drawn without it
    model_config = ConfigDict(extra="forbid")

    prompt: str
    model: str = "Z-Image-Turbo-mflux-4bit"
    n: int = Field(default=1, ge=1, le=10)
    size: str = "1024x1024"
    response_format: str = "b64_json"
    # OpenAI's fields (routers/image_openai.py says what each does)
    output_format: str | None = None
    output_compression: int | None = None
    stream: bool | None = None
    partial_images: int | None = None
    quality: str | None = None
    style: str | None = None
    moderation: str | None = None
    input_fidelity: str | None = None
    complexity: str | None = None
    frame_count: int | None = None
    frame_duration_ms: int | None = None
    markup: str | None = None
    svg: dict | str | None = None
    user: str | None = None
    safety_identifier: str | None = None
    num_inference_steps: int | None = Field(
        default=None, ge=1, le=100
    )  # None = the engine's default_steps
    seed: int | None = None
    preview_interval: int = (
        0  # Decode & emit intermediate preview every N steps (0=off)
    )
    # ControlNet (Z-Image-Fun-Controlnet-Union): a control map (canny/depth/pose/edge)
    # as base64 PNG/JPEG. When set, structure follows the control map. LoRA and
    # (word:weight) emphasis need no field — they're written inline in `prompt`
    # (<lora:name:0.7>, (word:1.3)) and applied transparently.
    # "transparent" asks an RGBA-capable model (Qwen-Image-2.1) for an alpha channel; "auto"/"opaque" return RGB.
    background: str = "auto"
    control_image: str | None = None
    control_scale: float | None = Field(
        default=None, ge=0.0, le=2.0
    )  # unset: the model's own
    negative_prompt: str | None = None
    guidance_scale: float | None = None
    # Write the recipe (prompt, seed, steps, size, model, LoRA names) into the picture itself. Off unless the
    # setting YUNSHU_IMAGE_METADATA is on: the recipe travels inside a file that gets shared.
    embed_metadata: bool | None = None
    enhance_prompt: bool = False

    @model_validator(mode="after")
    def validate_request(self):
        require_text("prompt", self.prompt)
        if self.size == "auto":
            self.size = "1024x1024"
        if self.background not in ("auto", "transparent", "opaque"):
            raise ValueError(
                f"background: must be 'auto', 'transparent' or 'opaque', got '{self.background}'"
            )
        if self.response_format not in ("b64_json", "url"):
            raise ValueError(
                f"response_format: must be 'b64_json' or 'url', got '{self.response_format}'"
            )
        return self


def _guidance_kwargs(engine, req) -> dict:
    """``guidance_scale`` / ``negative_prompt`` for a model that uses them (``_refuse_unused`` 400s the others)."""
    if not getattr(engine, "supports_guidance", False):
        return {}
    return {
        "guidance_scale": req.guidance_scale,
        "negative_prompt": req.negative_prompt or "",
    }


def _generation_args(engine, req, width: int, height: int, steps, seed: int) -> dict:
    """What the engine is asked for one generated picture, streamed or not."""
    return dict(
        prompt=req.prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        seed=seed,
        background=req.background,
        embed_metadata=req.embed_metadata,
        **({"enhance_prompt": True} if getattr(req, "enhance_prompt", False) else {}),
        **_guidance_kwargs(engine, req),
    )


def _edit_args(engine, req, image: bytes, width, height, steps, seed: int) -> dict:
    """What the engine is asked for one edit, streamed or not (mask, references: the caller's ``extra``).

    A model that edits by reference keeps the whole source unless a strength is asked for; one that redraws the source
    gets the route's default. A masked area is painted anew unless the caller asks to keep some of it."""
    strength = {}
    asked = "denoise_strength" in req.model_fields_set
    if req.mask and not asked:
        strength["denoise_strength"] = 1.0
    elif asked or getattr(engine, "edit_mode", "image_to_image") not in (
        "instruction",
        "upscale",
    ):
        strength["denoise_strength"] = req.denoise_strength
    return dict(
        **strength,
        prompt=req.prompt,
        image=image,
        width=width,
        height=height,
        num_inference_steps=steps,
        seed=seed,
        embed_metadata=req.embed_metadata,
        **({"enhance_prompt": True} if getattr(req, "enhance_prompt", False) else {}),
        **(
            {"softness": req.softness}
            if getattr(req, "softness", None) is not None
            else {}
        ),
        **_guidance_kwargs(engine, req),
    )


def _refuse_unused(engine, model: str, req) -> None:
    """A parameter the model would ignore is a 400 that says so, never a picture that looks as if it applied."""
    if getattr(req, "enhance_prompt", False) and getattr(req, "control_image", None):
        raise HTTPException(400, "enhance_prompt: not supported with control_image")
    if getattr(req, "enhance_prompt", False) and not getattr(
        engine, "supports_prompt_enhancement", False
    ):
        raise HTTPException(400, f"enhance_prompt: {model} cannot enhance the prompt")
    if (
        getattr(req, "softness", None) is not None
        and getattr(engine, "edit_mode", "") != "upscale"
    ):
        raise HTTPException(400, f"softness: {model} is not an upscaler")
    if getattr(engine, "edit_mode", "") == "upscale" and req.guidance_scale is not None:
        raise HTTPException(
            400, f"guidance_scale: {model} upscales without text guidance"
        )
    if req.negative_prompt and not getattr(
        engine, "supports_negative_prompt", getattr(engine, "supports_guidance", False)
    ):
        raise HTTPException(
            status_code=400,
            detail=f"negative_prompt: {model} cannot use a negative prompt",
        )
    if (
        not getattr(engine, "supports_guidance", False)
        and req.guidance_scale is not None
        and req.guidance_scale > 1
    ):
        raise HTTPException(
            status_code=400,
            detail=f"guidance_scale: {model} runs without guidance; omit it",
        )


@router.post("/images/generations")
async def create_image(req: ImageGenerateRequest, request: Request) -> Response:
    """Generate images from text prompt (OpenAI /v1/images/generations compatible)."""
    registry = request.app.state.registry
    from ..auth_guard import check_permission as _check_permission

    _check_permission(request, "can_infer")
    manager = registry.model_manager
    # No early manager-None guard: single-model mode has no manager and resolves via
    # the served global engine in _select_image_engine; a missing image model 404s below.

    from yunshu_engine.image_engine import ImageGenEngine

    # Find image gen engine — match by model_id. Was: primary model_id match
    # then a first-of-type fallback that served the WRONG model. Dropped that fallback.
    img_engine = _select_image_engine(registry, manager, req.model)

    if img_engine is None:
        # Try loading by model name
        engine = await load_media_engine(manager, req.model) if manager else None
        if isinstance(engine, ImageGenEngine):
            img_engine = engine

    if img_engine is None:
        raise HTTPException(
            status_code=404,
            detail=wrong_modality_detail(registry, "image", req.model)
            or f"Image generation model '{req.model}' not found",
        )
    _refuse_unused(img_engine, req.model, req)
    opts = image_openai.options(req, img_engine, req.model)

    # Parse size — reject malformed values rather than silently fall back so
    # callers don't get a 1024x1024 image when they asked for "512x512" with a
    # typo or wrong type.
    try:
        width, height = map(int, req.size.split("x"))
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid size '{req.size}': expected '<width>x<height>' (e.g. '1024x1024')",
        ) from None

    # Validate dimensions: multiples of 64, within 64–2048
    if not (
        IMAGE_SIDE_MIN <= width <= IMAGE_SIDE_MAX
        and IMAGE_SIDE_MIN <= height <= IMAGE_SIDE_MAX
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions must be between 64 and 2048, got {width}x{height}",
        )
    if width % IMAGE_SIDE_STEP != 0 or height % IMAGE_SIDE_STEP != 0:
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions must be multiples of 64, got {width}x{height}",
        )

    # Decode the optional control image INSIDE a guard: _decode_image_b64 raises
    # binascii.Error (a ValueError) on malformed base64. Left bare, that propagated
    # to the global handler as a 500, while every sibling image route correctly
    # returns 400 for bad base64. Match them.
    try:
        control_bytes = (
            _decode_image_b64(req.control_image) if req.control_image else None
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=400, detail="Invalid base64 control_image data"
        ) from None
    images_data = []
    _steps = opts.steps
    if req.stream:
        if control_bytes is not None:
            raise HTTPException(400, "stream: not with control_image")
        _seed = req.seed if req.seed is not None else _rand_seed()
        _args = _generation_args(img_engine, req, width, height, _steps, _seed)
        return _picture_stream(
            request,
            "image_generation",
            req.model,
            opts,
            f"{width}x{height}",
            lambda cancel: img_engine.generate_image(**_args, cancel_event=cancel),
            (
                lambda cancel: img_engine.generate_image_stream(
                    **_args,
                    preview_interval=max(1, _steps // (opts.partial_images + 1)),
                    cancel_event=cancel,
                )
            )
            if getattr(img_engine, "supports_streaming", False)
            else None,
        )
    # client-disconnect cancellation: a many-step model and ``n`` pictures are not computed for nobody.
    # Register once; unregister in finally.
    from ..modality_metrics import note

    note(model=req.model)
    _img_cancel, _img_tracker, _img_id = _register_image_cancel(req.model)
    try:
        for i in range(req.n):
            _seed = (
                ((req.seed + i) & 0x7FFFFFFFFFFFFFFF)
                if req.seed is not None
                else _rand_seed()
            )
            if control_bytes is not None:
                png_bytes = await run_with_disconnect_guard(
                    request,
                    img_engine.generate_controlled_image(
                        req.prompt,
                        control_bytes,
                        **(
                            {"control_scale": req.control_scale}
                            if req.control_scale is not None
                            else {}
                        ),
                        width=width,
                        height=height,
                        num_inference_steps=_steps,
                        seed=_seed,
                        cancel_event=_img_cancel,
                        **_guidance_kwargs(img_engine, req),
                    ),
                    cancel_event=_img_cancel,
                )
                if png_bytes is None:  # client disconnected → stop the n-loop
                    break
            else:
                png_bytes = await run_with_disconnect_guard(
                    request,
                    img_engine.generate_image(
                        **_generation_args(
                            img_engine, req, width, height, _steps, _seed
                        ),
                        cancel_event=_img_cancel,
                    ),
                    cancel_event=_img_cancel,
                )
                if png_bytes is None:  # client disconnected → stop the n-loop
                    break

            b64 = await image_openai.encoded(png_bytes, opts)
            if req.response_format == "b64_json":
                # OpenAI spec: only b64_json field populated
                images_data.append(
                    {
                        "b64_json": b64,
                    }
                )
            else:
                # response_format == "url": OpenAI spec wants HTTP(S) URL in url field.
                # Yunshu does not host generated images, so we surface the same data via
                # b64_json (spec-correct field for inline payloads) and keep the data URI
                # in url for backwards-compat with existing clients.
                images_data.append(
                    {
                        "url": f"data:image/{opts.format};base64,{b64}",
                        "b64_json": b64,
                    }
                )
    except MemoryError:
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except NotImplementedError as e:
        logger.warning("Image generation not implemented for this model: %s", e)
        raise HTTPException(status_code=501, detail=str(e)) from None
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    except Exception as e:
        logger.error(f"Image generation error: {e}", exc_info=True)
        # SECURITY: don't echo the raw exception (leaks filesystem paths /
        # model internals / library error text) to the client — log it server-side,
        # return a generic message like the sibling routes (scoring/audio).
        raise HTTPException(status_code=500, detail="Image generation failed") from None
    finally:
        _unregister_image_cancel(_img_tracker, _img_id)

    note(
        images=len(images_data),
        steps=(_steps if _steps is not None else 4) * len(images_data),
    )
    return JSONResponse(
        {
            "created": int(time.time()),
            "data": images_data,
        }
    )


@router.post("/images/generations/stream")
async def stream_image_generation(req: ImageGenerateRequest, request: Request):
    """Stream image generation progress as SSE events."""
    registry = request.app.state.registry
    from ..auth_guard import check_permission as _check_permission

    _check_permission(request, "can_infer")
    manager = registry.model_manager
    # No early manager-None guard: single-model mode has no manager and resolves via
    # the served global engine in _select_image_engine; a missing image model 404s below.

    from yunshu_engine.image_engine import ImageGenEngine

    # Match by model_id; dropped the first-of-type fallback that served the wrong
    # (unauthorized) model. Consistent with the non-streaming path.
    img_engine = _select_image_engine(registry, manager, req.model)
    from ..modality_metrics import note as _note_image

    _note_image(model=req.model)

    if img_engine is None:
        # Try loading by model name
        engine = await load_media_engine(manager, req.model) if manager else None
        if isinstance(engine, ImageGenEngine):
            img_engine = engine

    if img_engine is None:
        raise HTTPException(
            status_code=404,
            detail=wrong_modality_detail(registry, "image", req.model)
            or "No image generation engine available",
        )
    _refuse_unused(img_engine, req.model, req)

    # Parse and validate size — reject malformed values rather than silently
    # fall back so callers see an explicit 400 (consistent with /generations).
    try:
        width, height = map(int, req.size.split("x"))
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid size '{req.size}': expected '<width>x<height>' (e.g. '1024x1024')",
        ) from None
    if not (
        IMAGE_SIDE_MIN <= width <= IMAGE_SIDE_MAX
        and IMAGE_SIDE_MIN <= height <= IMAGE_SIDE_MAX
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions must be between 64 and 2048, got {width}x{height}",
        )
    if width % IMAGE_SIDE_STEP != 0 or height % IMAGE_SIDE_STEP != 0:
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions must be multiples of 64, got {width}x{height}",
        )

    # Register with request tracker for cancellation support
    import uuid as _uuid

    _img_id = f"img-{_uuid.uuid4().hex[:24]}"
    _img_tracker = None
    _img_gen = None
    _cancel_event = None
    try:
        from yunshu_engine.request_tracker import get_request_tracker

        _img_tracker = get_request_tracker()
        _img_gen = _img_tracker.register(_img_id, req.model)
        _cancel_event = _img_gen.cancel_event
    except Exception:
        _img_tracker = None

    # an unseeded request must get a FRESH random seed (matching every
    # other image endpoint). Passing req.seed=None straight through made
    # _stream_sync fall back to a hardcoded seed 42 → identical image on every
    # call, contradicting the _rand_seed contract (the n-identical fix).
    _stream_seed = req.seed if req.seed is not None else _rand_seed()

    _stream_steps = req.num_inference_steps or getattr(img_engine, "default_steps", 4)
    _stream_args = _generation_args(
        img_engine, req, width, height, _stream_steps, _stream_seed
    )

    async def _chunks():
        if getattr(img_engine, "supports_streaming", False):
            async for chunk in img_engine.generate_image_stream(
                **_stream_args,
                preview_interval=req.preview_interval,
                cancel_event=_cancel_event,
            ):
                yield chunk
            return
        # no halfway-picture decoder: the stream is the finished picture alone
        png = await img_engine.generate_image(
            **_stream_args, cancel_event=_cancel_event
        )
        yield {"image": png, "is_final": True, "step": _stream_steps}

    async def _progress_stream():
        async for chunk in _chunks():
            if _cancel_event is not None and _cancel_event.is_set():
                yield f"data: {json.dumps({'type': 'cancelled'})}\n\n"
                # emit the SSE terminator on cancel too. Every other terminal
                # path here (final-image, error) ends with [DONE]; the cancel path
                # returned without it, so a strict SSE client waiting for [DONE] could
                # hang until socket close.
                yield "data: [DONE]\n\n"
                return
            if chunk.get("is_final") and chunk.get("image"):
                b64 = await asyncio.to_thread(image_openai.b64, chunk["image"])
                yield f"data: {json.dumps({'step': chunk['step'], 'progress': 1.0, 'image': b64, 'is_final': True})}\n\n"
                yield "data: [DONE]\n\n"
            elif not chunk.get("is_final") and chunk.get("image"):
                b64 = await asyncio.to_thread(image_openai.b64, chunk["image"])
                yield f"data: {json.dumps({'step': chunk['step'], 'total_steps': chunk['total_steps'], 'progress': chunk['progress'], 'image': b64, 'is_final': False, 'is_preview': True})}\n\n"
            elif not chunk.get("is_final"):
                yield f"data: {json.dumps({'step': chunk['step'], 'total_steps': chunk['total_steps'], 'progress': chunk['progress'], 'is_final': False})}\n\n"
        # cancelled between two steps: the engine ends without another chunk
        if _cancel_event is not None and _cancel_event.is_set():
            yield f"data: {json.dumps({'type': 'cancelled'})}\n\n"
            yield "data: [DONE]\n\n"

    from ..streaming import with_sse_keepalive

    async def _wrapped_stream():
        try:
            async for event in with_sse_keepalive(
                _progress_stream(),
                http_request=request,
                cancel_event=_cancel_event,
            ):
                yield event.encode("utf-8") if isinstance(event, str) else event
        except MemoryError:
            yield f"data: {json.dumps({'error': {'message': 'Out of GPU memory', 'type': 'memory_error'}})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        except (
            ValueError
        ) as e:  # the request's own fault (a LoRA that does not fit): say which
            yield f"data: {json.dumps({'error': {'message': str(e), 'type': 'invalid_request_error'}})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"Image streaming error: {e}", exc_info=True)
            yield f"data: {json.dumps({'error': {'message': 'Image generation failed', 'type': 'server_error'}})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        finally:
            if _img_tracker is not None:
                with contextlib.suppress(Exception):
                    _img_tracker.unregister(_img_id)

    return StreamingResponse(
        _wrapped_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


class ImageVariationsRequest(BaseModel):
    # a field that is not one of these is a 400 that names it, never a picture drawn without it
    model_config = ConfigDict(extra="forbid")

    image: str  # base64 encoded image
    model: str = "Z-Image-Turbo-mflux-4bit"
    n: int = Field(default=1, ge=1, le=10)
    size: str = "1024x1024"
    response_format: str = "b64_json"
    num_inference_steps: int = Field(default=4, ge=1, le=100)
    seed: int | None = None
    negative_prompt: str | None = None
    guidance_scale: float | None = None
    embed_metadata: bool | None = None  # see ImageGenerateRequest.embed_metadata
    user: str | None = None  # OpenAI's, unused
    # Variations carry NO prompt, so the source image is the only signal. A high
    # denoise_strength + empty prompt destroys the subject and the unguided
    # denoise produces an unrelated image; keep it low so the subject is varied,
    # not replaced. (Edits use 0.8 because their prompt re-guides the denoise.)
    denoise_strength: float = Field(
        validation_alias=_STRENGTH,
        default=0.45,
        ge=0.0,
        le=1.0,
        description="How much to re-denoise (0=keep source, 1=full)",
    )

    @model_validator(mode="after")
    def validate_request(self):
        require_text("image", self.image)
        if self.response_format not in ("b64_json", "url"):
            raise ValueError(
                f"response_format: must be 'b64_json' or 'url', got '{self.response_format}'"
            )
        return self


async def _image_request(request: Request, cls):
    """Body of an image edit / variation: multipart/form-data like the OpenAI API and its SDKs send
    (`image` file, `prompt`, `n`, `size`, ...), or JSON with a base64 `image` (Yunshu's original
    shape). A ``mask`` belongs to edits; variations refuse it rather than drop it."""

    from fastapi.exceptions import RequestValidationError
    from pydantic import ValidationError

    ctype = request.headers.get("content-type", "").lower()
    if ctype.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        data: dict = {}
        for key, val in (await request.form()).multi_items():
            if hasattr(val, "read"):
                if key == "mask":
                    raw = await val.read()
                    if len(raw) > MAX_IMAGE_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413, detail=f"Mask too large ({len(raw)} bytes)"
                        )
                    data["mask"] = base64.b64encode(raw).decode("ascii")
                elif key in ("image", "image[]"):
                    raw = await val.read()
                    if len(raw) > MAX_IMAGE_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Image too large ({len(raw)} bytes)",
                        )
                    b64 = base64.b64encode(raw).decode("ascii")
                    if "image" not in data:
                        data["image"] = b64
                    else:  # a further reference image (Qwen-Image-2.1 edits take up to 10)
                        data.setdefault("images", []).append(b64)
            else:
                data.setdefault(key, val)
    else:
        try:
            data = await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid JSON body") from None
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="body must be a JSON object")
    if data.get("mask") and "mask" not in cls.model_fields:
        raise HTTPException(
            status_code=400, detail="mask is a parameter of /v1/images/edits only"
        )
    try:
        return cls.model_validate(data)
    except ValidationError as exc:
        raise RequestValidationError(
            [
                {**e, "loc": ("body", *e["loc"])}
                for e in exc.errors(include_url=False, include_context=False)
            ]
        ) from None


@router.post("/images/variations")
async def create_image_variation(request: Request) -> JSONResponse:
    """Generate variations of an input image (OpenAI /v1/images/variations compatible).

    Uses the input image as a conditioning signal for the diffusion model.
    The image is decoded and used as a starting point for the generation. Multipart (the OpenAI
    SDK) or JSON with a base64 image.
    """
    registry = request.app.state.registry
    from ..auth_guard import check_permission as _check_permission

    _check_permission(request, "can_infer")
    req = await _image_request(request, ImageVariationsRequest)

    try:
        image_bytes = _decode_image_b64(req.image)
        if len(image_bytes) > MAX_IMAGE_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413, detail=f"Image too large ({len(image_bytes)} bytes)"
            )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=400, detail="Invalid base64 image data"
        ) from None

    manager = registry.model_manager
    # No early manager-None guard: single-model mode has no manager and resolves via
    # the served global engine in _select_image_engine; a missing image model 404s below.

    # match by model_id (was first-of-type, ignoring req.model — wrong-model serving).
    img_engine = _select_image_engine(registry, manager, req.model)
    if img_engine is None and manager is not None:
        from yunshu_engine.image_engine import ImageGenEngine

        engine = await load_media_engine(manager, req.model)
        if isinstance(engine, ImageGenEngine):
            img_engine = engine
    from ..modality_metrics import note as _note_image

    _note_image(model=req.model)

    if img_engine is None:
        raise HTTPException(
            status_code=404,
            detail=wrong_modality_detail(registry, "image", req.model)
            or "No image generation model available",
        )
    _refuse_unused(img_engine, req.model, req)

    try:
        width, height = map(int, req.size.split("x"))
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid size '{req.size}': expected '<width>x<height>' (e.g. '1024x1024')",
        ) from None

    # Validate dimensions (same rules as /images/generations)
    if not (
        IMAGE_SIDE_MIN <= width <= IMAGE_SIDE_MAX
        and IMAGE_SIDE_MIN <= height <= IMAGE_SIDE_MAX
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions must be between 64 and 2048, got {width}x{height}",
        )
    if width % IMAGE_SIDE_STEP != 0 or height % IMAGE_SIDE_STEP != 0:
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions must be multiples of 64, got {width}x{height}",
        )

    # client-disconnect cancellation (the cancel keystone — the
    # NON-streaming image routes never got it; only the streaming generate path did,
    # despite commit note). An abandoned n>1 request otherwise runs all n diffusions
    # to completion on the serial GPU executor, head-of-line-blocking other work. The
    # engine's generate() honors cancel_event mid-diffusion, so wrapping each call in the
    # disconnect guard aborts the in-flight image and (via the persisted event) skips the
    # rest.
    _img_cancel, _img_tracker, _img_id = _register_image_cancel(req.model)
    try:
        # Generate variation using the input image as conditioning
        images = []
        for i in range(req.n):
            seed = (
                ((req.seed + i) & 0x7FFFFFFFFFFFFFFF)
                if req.seed is not None
                else _rand_seed()
            )
            result = await run_with_disconnect_guard(
                request,
                img_engine.generate(
                    prompt="",
                    num_inference_steps=req.num_inference_steps,
                    seed=seed,
                    image=image_bytes,
                    width=width,
                    height=height,
                    denoise_strength=req.denoise_strength,
                    cancel_event=_img_cancel,
                ),
                cancel_event=_img_cancel,
            )
            if result is None:  # client disconnected → stop the n-loop
                break
            if isinstance(result, list):
                images.extend(result)
            else:
                images.append(result)

        data = []
        for img in images:
            b64 = await asyncio.to_thread(image_openai.b64, img)
            # honor response_format="url" (variations + edits validated it as a
            # legal value but always returned b64_json only, unlike /generations//inpaint/
            # /controlnet//depth-guided — a client keying on `url` got a 200 missing it).
            if req.response_format == "b64_json":
                data.append({"b64_json": b64})
            else:
                data.append({"url": f"data:image/png;base64,{b64}"})

        _note_image(images=len(data))
        return JSONResponse(
            {
                "created": int(time.time()),
                "data": data,
            }
        )
    except MemoryError:
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e)) from None
    except ValueError as e:  # e.g. more reference images than the model takes
        # an internal ValueError looks the same to the caller: keep where it came from
        logger.warning("image request refused: %s", e, exc_info=True)
        raise HTTPException(status_code=400, detail=str(e)) from None
    except Exception as e:
        logger.error(f"Image variation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Image variation failed") from None
    finally:
        _unregister_image_cancel(_img_tracker, _img_id)


class ImageEditsRequest(BaseModel):
    # a field that is not one of these is a 400 that names it, never a picture drawn without it
    model_config = ConfigDict(extra="forbid")

    image: str  # base64 encoded source image
    prompt: str = ""  # required for edits; omitted for prompt-free upscaling
    model: str = "Z-Image-Turbo-mflux-4bit"
    n: int = Field(default=1, ge=1, le=10)
    size: str = "1024x1024"
    response_format: str = "b64_json"
    num_inference_steps: int | None = Field(
        default=None, ge=1, le=100
    )  # None = the engine's default_steps
    seed: int | None = None
    negative_prompt: str | None = None
    guidance_scale: float | None = None
    embed_metadata: bool | None = None  # see ImageGenerateRequest.embed_metadata
    enhance_prompt: bool = False
    softness: float | None = Field(default=None, ge=0.0, le=1.0)
    denoise_strength: float = Field(
        validation_alias=_STRENGTH,
        default=0.6,  # diffusers' ZImageImg2ImgPipeline, the recipe of Z-Image-Turbo
        ge=0.0,
        le=1.0,
        description="How much to re-denoise (1.0=full, 0.0=keep source)",
    )
    images: list[str] | None = (
        None  # more reference images (base64), Qwen-Image-2.1 takes up to 10 in all
    )
    # "transparent" asks an RGBA-capable model (Qwen-Image-2.1) for an alpha channel; "auto"/"opaque" return RGB.
    # OpenAI: a PNG the size of the image whose transparent areas are edited; the rest is kept
    mask: str | None = None
    background: str = "auto"
    output_format: str | None = None
    output_compression: int | None = None
    stream: bool | None = None
    partial_images: int | None = None
    quality: str | None = None
    style: str | None = None
    moderation: str | None = None
    input_fidelity: str | None = None
    complexity: str | None = None
    frame_count: int | None = None
    frame_duration_ms: int | None = None
    markup: str | None = None
    svg: dict | str | None = None
    user: str | None = None
    safety_identifier: str | None = None

    @model_validator(mode="after")
    def validate_request(self):
        require_text("image", self.image)
        if self.background not in ("auto", "transparent", "opaque"):
            raise ValueError(
                f"background: must be 'auto', 'transparent' or 'opaque', got '{self.background}'"
            )
        if self.response_format not in ("b64_json", "url"):
            raise ValueError(
                f"response_format: must be 'b64_json' or 'url', got '{self.response_format}'"
            )
        return self


def _checked_mask(image: bytes, mask_b64: str) -> bytes:
    """The mask's bytes; 400 unless it is an image the size of ``image`` with transparency."""
    import io

    from PIL import Image, UnidentifiedImageError

    try:
        mask = _decode_image_b64(mask_b64)
        with Image.open(io.BytesIO(mask)) as m, Image.open(io.BytesIO(image)) as src:
            if m.size != src.size:
                raise HTTPException(
                    status_code=400,
                    detail=f"mask is {m.size[0]}x{m.size[1]}, the image {src.size[0]}x{src.size[1]}: they must match",
                )
            if m.mode not in ("RGBA", "LA", "PA") and "transparency" not in m.info:
                raise HTTPException(
                    status_code=400,
                    detail="mask needs transparency: its transparent areas are the ones to edit",
                )
    except (ValueError, UnidentifiedImageError):
        raise HTTPException(status_code=400, detail="Invalid mask image") from None
    return mask


@router.post("/images/edits")
async def create_image_edit(request: Request) -> Response:
    """Edit an image based on a text prompt (OpenAI /v1/images/edits compatible).

    Combines the input image with a text prompt to generate an edited version. Multipart (the
    OpenAI SDK) or JSON with a base64 image.
    """
    registry = request.app.state.registry
    from ..auth_guard import check_permission as _check_permission

    _check_permission(request, "can_infer")
    req = await _image_request(request, ImageEditsRequest)

    try:
        image_bytes = _decode_image_b64(req.image)
        if len(image_bytes) > MAX_IMAGE_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413, detail=f"Image too large ({len(image_bytes)} bytes)"
            )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=400, detail="Invalid base64 image data"
        ) from None

    manager = registry.model_manager
    # No early manager-None guard: single-model mode has no manager and resolves via
    # the served global engine in _select_image_engine; a missing image model 404s below.

    # match by model_id (was first-of-type, ignoring req.model — wrong-model serving).
    img_engine = _select_image_engine(registry, manager, req.model)
    if img_engine is None and manager is not None:
        from yunshu_engine.image_engine import ImageGenEngine

        engine = await load_media_engine(manager, req.model)
        if isinstance(engine, ImageGenEngine):
            img_engine = engine
    from ..modality_metrics import note as _note_image

    _note_image(model=req.model)

    if img_engine is None:
        raise HTTPException(
            status_code=404,
            detail=wrong_modality_detail(registry, "image", req.model)
            or "No image generation model available",
        )
    if not req.prompt.strip() and getattr(img_engine, "edit_mode", "") != "upscale":
        raise HTTPException(400, "prompt: must not be empty")
    _refuse_unused(img_engine, req.model, req)
    opts = image_openai.options(req, img_engine, req.model)
    if req.images and 1 + len(req.images) > getattr(img_engine, "max_references", 1):
        raise HTTPException(
            400,
            f"image: {req.model} takes {getattr(img_engine, 'max_references', 1)} picture(s) per edit",
        )
    if req.size == "auto":
        req.size = image_openai.auto_size(
            image_bytes, IMAGE_SIDE_MIN, IMAGE_SIDE_MAX, IMAGE_SIDE_STEP
        )

    try:
        width, height = map(int, req.size.split("x"))
    except (ValueError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid size '{req.size}': expected '<width>x<height>' (e.g. '1024x1024')",
        ) from None

    # Validate dimensions
    if not (
        IMAGE_SIDE_MIN <= width <= IMAGE_SIDE_MAX
        and IMAGE_SIDE_MIN <= height <= IMAGE_SIDE_MAX
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions must be between 64 and 2048, got {width}x{height}",
        )
    if width % IMAGE_SIDE_STEP != 0 or height % IMAGE_SIDE_STEP != 0:
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions must be multiples of 64, got {width}x{height}",
        )

    _edit_extra: dict = {}
    if req.mask:
        if not getattr(img_engine, "supports_mask", False):
            raise HTTPException(
                status_code=400,
                detail=f"mask is not supported by {req.model}; send the edit without it",
            )
        if req.images:
            raise HTTPException(
                status_code=400, detail="mask edits one image: send no reference images"
            )
        _edit_extra["mask"] = _checked_mask(image_bytes, req.mask)
    if req.images or req.background != "auto":
        try:
            _more = [_decode_image_b64(b) for b in (req.images or [])]
        except Exception:
            raise HTTPException(
                status_code=400, detail="Invalid base64 data in images"
            ) from None
        _edit_extra |= {"images": _more, "background": req.background}
    if req.stream:

        async def edited(cancel):
            seed = req.seed if req.seed is not None else _rand_seed()
            result = await img_engine.generate(
                **_edit_args(
                    img_engine, req, image_bytes, width, height, opts.steps, seed
                ),
                cancel_event=cancel,
                **_edit_extra,
            )
            return result[0] if isinstance(result, list) and result else result

        return _picture_stream(
            request, "image_edit", req.model, opts, f"{width}x{height}", edited
        )
    # client-disconnect cancellation (see _register_image_cancel / the variation
    # route) — the engine's generate() honors cancel_event mid-diffusion.
    _img_cancel, _img_tracker, _img_id = _register_image_cancel(req.model)
    try:
        images = []
        for i in range(req.n):
            seed = (
                ((req.seed + i) & 0x7FFFFFFFFFFFFFFF)
                if req.seed is not None
                else _rand_seed()
            )
            result = await run_with_disconnect_guard(
                request,
                img_engine.generate(
                    **_edit_args(
                        img_engine, req, image_bytes, width, height, opts.steps, seed
                    ),
                    cancel_event=_img_cancel,
                    **_edit_extra,
                ),
                cancel_event=_img_cancel,
            )
            if result is None:  # client disconnected → stop the n-loop
                break
            if isinstance(result, list):
                images.extend(result)
            else:
                images.append(result)

        data = []
        for img in images:
            b64 = await image_openai.encoded(img, opts)
            # honor response_format="url" (variations + edits validated it as a
            # legal value but always returned b64_json only, unlike /generations//inpaint/
            # /controlnet//depth-guided — a client keying on `url` got a 200 missing it).
            if req.response_format == "b64_json":
                data.append({"b64_json": b64})
            else:
                data.append({"url": f"data:image/{opts.format};base64,{b64}"})

        _note_image(images=len(data))
        return JSONResponse(
            {
                "created": int(time.time()),
                "data": data,
            }
        )
    except MemoryError:
        raise HTTPException(status_code=507, detail="Out of GPU memory") from None
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e)) from None
    except ValueError as e:  # e.g. more reference images than the model takes
        # an internal ValueError looks the same to the caller: keep where it came from
        logger.warning("image request refused: %s", e, exc_info=True)
        raise HTTPException(status_code=400, detail=str(e)) from None
    except Exception as e:
        logger.error(f"Image edit error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Image edit failed") from None
    finally:
        _unregister_image_cancel(_img_tracker, _img_id)
