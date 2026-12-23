from __future__ import annotations

"""OpenAI Videos API compatible router: create, poll, download, list, delete.

A video takes minutes, so ``POST /v1/videos`` answers at once with a ``queued`` video object and a background task runs
the engine (one video at a time: a clip holds up to 30 GB of weights in one phase, so two must not overlap). The task
reports progress as the engine passes its phases and denoise steps; ``DELETE`` (or ``POST /v1/cancel`` with the video
id) stops a running job at the next step boundary. The finished MP4 (H.264 + AAC stereo) is served from
``GET /v1/videos/{id}/content``.

Shapes follow OpenAI's Videos API (``id`` / ``object: "video"`` / ``status`` queued|in_progress|completed|failed /
``progress`` 0-100 / ``seconds`` / ``size``). Not supported, with a named 501: ``input_reference`` (image-to-video) and
``remix``.
"""

import asyncio
import contextlib
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from fastapi import APIRouter, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError

from yunshu_engine.request_tracker import current_priority
from yunshu_engine.serving.work_scheduler import POLICY, PRESENCE

from ..auth_guard import actor as _actor
from ..auth_guard import check_permission as _check_permission
from ..auth_guard import resolve_owner
from ..model_guards import wrong_modality_detail
from ..ownership import may_access

if TYPE_CHECKING:
    from ..registry import EngineRegistry
from ._api_common import load_media_engine

logger = logging.getLogger(__name__)

router = APIRouter(tags=["videos"])

DEFAULT_SIZE = "768x448"
KEEP_FINISHED = 20  # finished videos (and their files) kept; the oldest go first
# a video no job names (an earlier process wrote it) is removed once this old
ORPHAN_AFTER_S = 24 * 3600


class VideoCreateRequest(BaseModel):
    prompt: str
    model: str = "MiniMax-H3"
    seconds: str | float | int | None = Field(
        default=None, description="Clip length in seconds, 5..15 (default 5)."
    )
    size: str = DEFAULT_SIZE
    seed: int | None = None
    num_inference_steps: int | None = Field(
        default=None, ge=1, le=100, description="Denoise steps (default: the engine's)."
    )
    turbo: bool = Field(
        default=False,
        description="Few-step mode with the community Turbo LoRA (4-8 steps, default 6): about 8x fewer evaluations, "
        "lower fidelity. Needs the adapter in the model directory.",
    )
    input_reference: Any | None = None


@dataclass
class VideoJob:
    id: str
    model: str
    prompt: str
    seconds: float
    size: str
    seed: int
    steps: int | None
    turbo: bool = False
    owner: str = ""  # empty = open (the single local user, or made before owners)
    created_at: int = field(default_factory=lambda: int(time.time()))
    status: str = "queued"
    progress: float = 0.0
    phase: str = ""
    completed_at: int | None = None
    error: dict[str, str] | None = None
    path: str | None = None
    timings: dict[str, float] = field(default_factory=dict)
    cancel_event: Any = None
    task: asyncio.Task | None = None

    def to_api(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": "video",
            "model": self.model,
            "status": self.status,
            "progress": int(round(self.progress * 100)),
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "expires_at": None,
            "error": self.error,
            "seconds": f"{self.seconds:g}",
            "size": self.size,
            "remixed_from_video_id": None,
        }


class VideoStore:
    """In-memory jobs plus the files they wrote (bounded)."""

    def __init__(self, root: str | None = None) -> None:
        self._jobs: dict[str, VideoJob] = {}
        self._root = root
        self._lock: asyncio.Lock | None = None
        self._swept = False

    @property
    def lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def root(self) -> str:
        if self._root is None:
            from yunshu_engine.paths import media_dir

            self._root = os.path.join(media_dir(), "videos")
        os.makedirs(self._root, exist_ok=True)
        if not self._swept:
            self._swept = True
            self._remove_orphans()
        return self._root

    def _remove_orphans(self) -> None:
        """Jobs live in memory, so the videos of an earlier process are reachable by nobody. Only old ones go: another
        server sharing the media directory may still serve a recent one."""
        limit = time.time() - ORPHAN_AFTER_S
        for path in Path(cast(str, self._root)).glob("video_*.mp4"):
            with contextlib.suppress(OSError):
                if path.stem not in self._jobs and path.stat().st_mtime < limit:
                    path.unlink()

    def add(self, job: VideoJob) -> None:
        self._jobs[job.id] = job
        done = [j for j in self._jobs.values() if j.status in ("completed", "failed")]
        for old in sorted(done, key=lambda j: j.created_at)[:-KEEP_FINISHED]:
            self.remove(old.id)

    def get(self, vid: str) -> VideoJob | None:
        return self._jobs.get(vid)

    def remove(self, vid: str) -> VideoJob | None:
        job = self._jobs.pop(vid, None)
        if job is not None and job.path:
            with contextlib.suppress(OSError):
                Path(job.path).unlink()
        return job

    def list(self) -> list[VideoJob]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)


def _store(request: Request) -> VideoStore:
    state = request.app.state
    store = getattr(state, "video_store", None)
    if store is None:
        store = state.video_store = VideoStore()
    return store


def parse_seconds(value: str | float | int | None) -> float:
    if value is None or value == "":
        return 5.0
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise HTTPException(
            400, f"Invalid seconds '{value}': expected a number"
        ) from None
    if not 5.0 <= seconds <= 15.0:
        raise HTTPException(
            400,
            f"seconds must be between 5 and 15 (the trained range), got {seconds:g}",
        )
    return seconds


def parse_size(size: str) -> tuple[int, int]:
    try:
        w, h = (int(x) for x in size.lower().split("x"))
    except (ValueError, AttributeError):
        raise HTTPException(
            400, f"Invalid size '{size}': expected '<width>x<height>' (e.g. '768x448')"
        ) from None
    return w, h


def _select_video_engine(registry: EngineRegistry, manager, model: str):
    """The loaded H3 engine whose model_id matches ``model`` (the lone loaded one when ``model`` is the default)."""
    from yunshu_engine.h3.engine import H3VideoEngine

    with contextlib.suppress(Exception):
        served = registry.get_engine()
        if isinstance(served, H3VideoEngine):
            return served
    if manager is None:
        return None
    first, ml = None, (model or "").lower()
    for entry in manager.list_entries():
        if entry.is_loaded and isinstance(
            getattr(entry, "engine", None), H3VideoEngine
        ):
            if entry.model_id == model or entry.model_id.lower() == ml:
                return entry.engine
            first = first or entry.engine
    registered = any(e.model_id.lower() == ml for e in manager.list_entries())
    return first if (first is not None and not registered) else None


async def _run(
    job: VideoJob, engine, store: VideoStore, width: int, height: int
) -> None:
    from yunshu_engine.request_tracker import get_request_tracker

    tracker = get_request_tracker()
    # the clip outlives its HTTP request; a background one is not work others must yield to
    held = None if POLICY.is_background(current_priority.get()) else PRESENCE.enter()
    try:
        async with store.lock:  # one clip at a time
            if job.cancel_event is not None and job.cancel_event.is_set():
                raise asyncio.CancelledError("cancelled before start")
            job.status = "in_progress"
            out = os.path.join(store.root(), f"{job.id}.mp4")

            def progress(frac: float, phase: str) -> None:
                job.progress, job.phase = frac, phase

            result = await engine.generate_video(
                job.prompt,
                out_path=out,
                width=width,
                height=height,
                seconds=job.seconds,
                steps=job.steps,
                seed=job.seed,
                turbo=job.turbo,
                progress=progress,
                cancel_event=job.cancel_event,
            )
            job.path, job.timings = result.path, result.timings
            job.seconds = result.seconds
            job.progress, job.status = 1.0, "completed"
            job.completed_at = int(time.time())
    except asyncio.CancelledError:
        job.status = "failed"
        job.error = {"code": "cancelled", "message": "The video was cancelled."}
    except (ValueError, NotImplementedError) as exc:
        job.status, job.error = (
            "failed",
            {"code": "invalid_request", "message": str(exc)},
        )
    except MemoryError:
        job.status, job.error = (
            "failed",
            {"code": "out_of_memory", "message": "Out of GPU memory."},
        )
    except Exception:
        logger.error("video %s failed", job.id, exc_info=True)
        job.status = "failed"
        job.error = {"code": "generation_failed", "message": "Video generation failed."}
    finally:
        if held is not None:
            held.leave()
        with contextlib.suppress(Exception):
            tracker.unregister(job.id)


async def _create_body(request: Request) -> VideoCreateRequest:
    """The create body as JSON, or as the multipart form the OpenAI SDK always sends."""
    try:
        if "multipart/form-data" in request.headers.get("content-type", ""):
            raw: Any = dict(await request.form())
        else:
            raw = await request.json()
        return VideoCreateRequest.model_validate(raw)
    except ValidationError as exc:
        raise RequestValidationError(
            [{**e, "loc": ("body", *e["loc"])} for e in exc.errors()]
        ) from None
    except ValueError:
        raise HTTPException(400, "Request body must be valid JSON") from None


@router.post("/videos")
async def create_video(request: Request) -> JSONResponse:
    req = await _create_body(request)
    registry = request.app.state.registry
    _check_permission(request, "can_infer")
    if req.input_reference is not None:
        raise HTTPException(
            501, "input_reference (image-to-video) is not available for MiniMax-H3 yet."
        )
    engine = _select_video_engine(registry, registry.model_manager, req.model)
    if engine is None and registry.model_manager is not None:
        from yunshu_engine.h3.engine import H3VideoEngine

        loaded = await load_media_engine(registry.model_manager, req.model)
        if isinstance(loaded, H3VideoEngine):
            engine = loaded
    if engine is None:
        raise HTTPException(
            404,
            wrong_modality_detail(registry, "video", req.model)
            or f"Video generation model '{req.model}' not found",
        )
    seconds = parse_seconds(req.seconds)
    width, height = parse_size(req.size)
    steps = req.num_inference_steps or engine.default_steps
    from yunshu_engine.h3 import layout

    try:  # every 400 before the job exists: size, length and step limits
        layout.validate_request(
            width, height, layout.frames_for_seconds(seconds), int(steps)
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None

    from yunshu_engine.request_tracker import get_request_tracker

    job = VideoJob(
        id=f"video_{secrets.token_hex(12)}",
        model=req.model,
        prompt=req.prompt,
        seconds=seconds,
        size=f"{width}x{height}",
        seed=req.seed if req.seed is not None else secrets.randbits(48),
        steps=req.num_inference_steps,
        turbo=req.turbo,
        owner=resolve_owner(request),
    )
    job.cancel_event = (
        get_request_tracker()
        .register(job.id, req.model or "video", owner=job.owner or None)
        .cancel_event
    )
    store = _store(request)
    store.add(job)
    job.task = asyncio.get_running_loop().create_task(
        _run(job, engine, store, width, height)
    )
    return JSONResponse(job.to_api())


@router.get("/videos")
async def list_videos(request: Request) -> JSONResponse:
    _check_permission(request, "can_infer")
    viewer = _actor(request)
    jobs = [j for j in _store(request).list() if may_access(j.owner, *viewer)]
    return JSONResponse(
        {
            "object": "list",
            "data": [j.to_api() for j in jobs],
            "first_id": jobs[0].id if jobs else None,
            "last_id": jobs[-1].id if jobs else None,
            "has_more": False,
        }
    )


def _job(request: Request, video_id: str) -> VideoJob:
    """The job as the caller may see it: another key's reads as not found."""
    _check_permission(request, "can_infer")
    job = _store(request).get(video_id)
    if job is None or not may_access(job.owner, *_actor(request)):
        raise HTTPException(404, f"No video with id '{video_id}'")
    return job


@router.get("/videos/{video_id}")
async def retrieve_video(video_id: str, request: Request) -> JSONResponse:
    return JSONResponse(_job(request, video_id).to_api())


@router.get("/videos/{video_id}/content")
async def video_content(video_id: str, request: Request, variant: str = "video"):
    job = _job(request, video_id)
    if variant != "video":
        raise HTTPException(
            400, f"variant '{variant}' is not available: only 'video' (MP4) is served"
        )
    if job.status != "completed" or not job.path or not os.path.exists(job.path):
        raise HTTPException(
            409,
            f"Video '{video_id}' is {job.status}; content is available once it is completed",
        )
    return FileResponse(job.path, media_type="video/mp4", filename=f"{video_id}.mp4")


@router.delete("/videos/{video_id}")
async def delete_video(video_id: str, request: Request) -> JSONResponse:
    store = _store(request)
    job = _job(request, video_id)
    if job.status in ("queued", "in_progress") and job.cancel_event is not None:
        job.cancel_event.set()  # stops at the next step boundary; the task then marks the job failed(cancelled)
        if job.task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(job.task), timeout=30)
    store.remove(video_id)
    return JSONResponse({"id": video_id, "object": "video.deleted", "deleted": True})


@router.post("/videos/{video_id}/remix")
async def remix_video(video_id: str, request: Request) -> JSONResponse:
    raise HTTPException(501, "remix is not available for MiniMax-H3.")
