"""Maintenance pause: unload every model and refuse inference while the gateway stays up.

``POST /v1/yunshu/maintenance {"paused": true, "reason": "...", "drain_timeout_s": 120}`` drains in-flight requests,
unloads every model (memory back to the machine) and answers inference with 503 + Retry-After; /v1/models, /health,
/metrics and the console keep working. ``{"paused": false}`` ends it and reloads the models that were loaded.
With ``wait_s`` a request that arrives is not refused but held for up to that long and answered when the pause ends;
``paused.waiting`` counts them, so whoever paused can give the machine back at the first one. A request with
``X-Yunshu-Class: background`` is held until the pause ends and is not counted.
A pause ends by itself after ``max_s`` (4 h; post it again to renew) and is kept
across a restart of the server. ``GET /v1/yunshu/maintenance`` shows the state. An operator route (like model load / unload).
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ...auth_guard import check_permission as _check_permission

router = APIRouter(tags=["yunshu"])

logger = logging.getLogger(__name__)


class MaintenanceRequest(BaseModel):
    paused: bool
    reason: str = Field(default="maintenance", max_length=200)
    drain_timeout_s: float = Field(default=120.0, ge=0, le=3600)
    retry_after_s: int = Field(default=60, ge=1, le=3600)
    max_s: float = Field(default=4 * 3600, gt=0, le=24 * 3600)
    wait_s: float = Field(default=0, ge=0, le=600)


def _manager(request: Request):
    manager = request.app.state.registry.model_manager
    if manager is None:
        raise HTTPException(status_code=400, detail="Multi-model mode not active")
    return manager


@router.get("/yunshu/maintenance")
async def maintenance_state(request: Request) -> dict:
    return {"paused": _manager(request).paused}


async def _reload(manager, model_ids: list[str]) -> None:
    for model_id in model_ids:
        try:
            await manager.get_engine(model_id)
        except Exception:  # noqa: BLE001 - a failed reload leaves the model on demand, logged
            logger.warning(
                "reload of %s after the pause failed", model_id, exc_info=True
            )


@router.post("/yunshu/maintenance")
async def set_maintenance(req: MaintenanceRequest, request: Request) -> dict:
    _check_permission(request, "can_unload_models")
    manager = _manager(request)
    if req.paused:
        out: dict = await manager.pause_serving(
            req.reason,
            drain_timeout_s=req.drain_timeout_s,
            retry_after_s=req.retry_after_s,
            max_s=req.max_s,
            wait_s=req.wait_s,
        )
        return out
    reload = manager.resume_serving()
    if reload:
        request.app.state.maintenance_reload = asyncio.create_task(
            _reload(manager, reload)
        )
    return {"paused": None, "reloading": reload}
