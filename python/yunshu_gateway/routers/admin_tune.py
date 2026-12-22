"""Speculation tuning for the console: which of spec off, the MTP head and a DFlash2 drafter is fastest for a model, measured.

- ``GET    /v1/yunshu/models/{id}/tune/spec``  the modes the model offers and the job (state, progress, result)
- ``POST   /v1/yunshu/models/{id}/tune/spec``  start ``yunshu tune spec`` in the background (202; 409 while a job runs)
- ``DELETE /v1/yunshu/models/{id}/tune/spec``  cancel the running job

The same command runs from the terminal (``yunshu tune spec``). Reads follow the inference endpoints' access; the rest needs ``admin``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from yunshu_engine import spec_tune
from yunshu_gateway.audit import log_operation, resolve_actor

from .. import tune_job
from ..auth_guard import check_permission as _check_permission
from .admin_prepare import resolve_model_path

router = APIRouter(tags=["yunshu"])


class TuneRequest(BaseModel):
    prompts: list[str] = Field(
        default_factory=list,
        description="your own prompts, measured beside the built-in ones",
    )
    rows: list[int] = Field(
        default_factory=lambda: [1, 4], description="concurrent streams to measure"
    )
    tokens: list[int] = Field(
        default_factory=lambda: [256, 1024], description="reply lengths to measure"
    )
    write: bool = Field(default=False, description="save the winner as YUNSHU_DRAFT")
    drafters: bool = Field(
        default=False,
        description="also compare every matching DFlash2 drafter and the drafter precisions",
    )
    targets: bool = Field(
        default=False,
        description="also measure other quantizations of this model (never written)",
    )


def _view(path: Path) -> dict[str, Any]:
    modes = spec_tune.available_modes(path)
    job = tune_job.current(path)
    return {
        "model_path": str(path),
        "modes": [
            {"name": m.name, "detail": m.detail, "setting": m.setting} for m in modes
        ],
        "tunable": len(modes) > 1,
        "job": job.poll() if job is not None else None,
    }


@router.get("/yunshu/models/{model_id:path}/tune/spec")
async def tune_spec_status(model_id: str, request: Request) -> dict[str, Any]:
    _check_permission(request, "can_manage_models")
    path = resolve_model_path(request.app.state.registry, model_id)
    return await asyncio.to_thread(_view, path)


@router.post("/yunshu/models/{model_id:path}/tune/spec", status_code=202)
async def tune_spec_start(
    model_id: str, request: Request, body: TuneRequest | None = None
) -> dict[str, Any]:
    _check_permission(request, "admin")
    path = resolve_model_path(request.app.state.registry, model_id)
    body = body or TuneRequest()
    if len(await asyncio.to_thread(spec_tune.available_modes, path)) < 2:
        raise HTTPException(
            400,
            "this model offers no speculative mode (no MTP head and no matching DFlash2 drafter)",
        )
    args = [
        "--rows",
        ",".join(str(n) for n in body.rows),
        "--tokens",
        ",".join(str(n) for n in body.tokens),
    ]
    if body.write:
        args.append("--write")
    if body.drafters:
        args.append("--drafters")
    if body.targets:
        args.append("--targets")
    prompts_file = None
    if body.prompts:
        import tempfile

        prompts_file = Path(
            tempfile.mkstemp(prefix="yunshu-tune-prompts-", suffix=".txt")[1]
        )
        prompts_file.write_text(
            "\n".join(" ".join(p.split()) for p in body.prompts if p.strip())
        )
        args += ["--prompts", str(prompts_file)]
    try:
        await asyncio.to_thread(tune_job.start, path, args)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    log_operation("model_tune_spec", model_id, "success", actor=resolve_actor(request))
    return await asyncio.to_thread(_view, path)


@router.delete("/yunshu/models/{model_id:path}/tune/spec")
async def tune_spec_cancel(model_id: str, request: Request) -> dict[str, Any]:
    _check_permission(request, "admin")
    path = resolve_model_path(request.app.state.registry, model_id)
    job = tune_job.current(path)
    if job is not None and job.state() == "running":
        await asyncio.to_thread(job.cancel)
    return await asyncio.to_thread(_view, path)
