"""Prepare (faster cold start) for the console: the one-time PLE repack of a Flash-Next model.

- ``GET    /v1/yunshu/models/{id}/prepare``  applicability, prepared or not, active storage, disk, job
- ``POST   /v1/yunshu/models/{id}/prepare``  start the repack in the background (202; 507 when the disk is short)
- ``DELETE /v1/yunshu/models/{id}/prepare``  cancel a running repack, else remove the prepared copy

The same job class backs ``yunshu prepare``. Reads follow the inference endpoints' access; the
rest needs ``admin``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from fastapi import APIRouter, HTTPException, Request

from yunshu_engine.arch import registry
from yunshu_gateway.audit import log_operation, resolve_actor

from ..auth_guard import check_permission as _check_permission
from .admin_models import loaded_paths, scan_disk

if TYPE_CHECKING:
    from ..registry import EngineRegistry

router = APIRouter(tags=["yunshu"])


def resolve_model_path(engine_registry: EngineRegistry, model_id: str) -> Path:
    manager = engine_registry.model_manager
    if manager is not None:
        entry = manager.get_entry(manager.resolve_model_id(model_id) or model_id)
        if entry is not None:
            return Path(entry.model_path)
    for row in scan_disk(False):
        if row["name"] == model_id:
            return Path(row["path"])
    for path, (registered, _loaded) in loaded_paths(engine_registry).items():
        if registered == model_id:
            return Path(path)
    raise HTTPException(404, f"model '{model_id}' not found")


def _view(path: Path) -> dict[str, Any]:
    # no arch declares a prepare job here: not applicable, as for a non-PLE pack
    mod = registry.prepare_module(path)
    info = mod.status(path) if mod is not None else {"applicable": False}
    job = mod.job_for(path) if mod is not None else None
    info["job"] = job.poll() if job is not None else None
    return info


@router.get("/yunshu/models/{model_id:path}/prepare")
async def prepare_status(model_id: str, request: Request) -> dict[str, Any]:
    engine_registry = request.app.state.registry
    _check_permission(request, "can_manage_models")
    path = resolve_model_path(engine_registry, model_id)
    return await asyncio.to_thread(_view, path)


@router.post("/yunshu/models/{model_id:path}/prepare", status_code=202)
async def prepare_start(model_id: str, request: Request) -> dict[str, Any]:
    engine_registry = request.app.state.registry
    _check_permission(request, "admin")
    path = resolve_model_path(engine_registry, model_id)
    mod = registry.prepare_module(path)
    info = (
        await asyncio.to_thread(mod.status, path)
        if mod is not None
        else {"applicable": False}
    )
    if not info["applicable"]:
        raise HTTPException(400, "this model has no PLE table to prepare")
    if info["prepared"]:
        return await asyncio.to_thread(_view, path)
    try:
        await asyncio.to_thread(cast(Any, mod).start_job, path)
    except cast(Any, mod).InsufficientDiskError as exc:
        raise HTTPException(
            507,
            {
                "message": str(exc),
                "needed_bytes": exc.needed,
                "free_bytes": exc.free,
                "path": exc.path,
            },
        ) from exc
    log_operation("model_prepare", model_id, "success", actor=resolve_actor(request))
    return await asyncio.to_thread(_view, path)


@router.delete("/yunshu/models/{model_id:path}/prepare")
async def prepare_cancel_or_remove(model_id: str, request: Request) -> dict[str, Any]:
    engine_registry = request.app.state.registry
    _check_permission(request, "admin")
    path = resolve_model_path(engine_registry, model_id)
    mod = registry.prepare_module(path)
    job = mod.job_for(path) if mod is not None else None
    if job is not None and job.state() == "running":
        await asyncio.to_thread(job.cancel)
        return await asyncio.to_thread(_view, path)
    if loaded_paths(engine_registry).get(str(path.resolve()), (None, False))[1]:
        raise HTTPException(
            409, "unload the model first: it may be reading the prepared copy"
        )
    if mod is not None:
        await asyncio.to_thread(mod.remove, path)
    log_operation(
        "model_prepare_remove", model_id, "success", actor=resolve_actor(request)
    )
    return await asyncio.to_thread(_view, path)
