"""In-flight request list, poll and cancel."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from yunshu_engine.request_tracker import get_request_tracker

from ...audit import resolve_actor
from ...auth_guard import check_permission as _check_permission
from ...auth_guard import is_admin
from ...x_yunshu import progress_payload, registry, served_model
from .snapshot import _requests

router = APIRouter(tags=["yunshu"])

logger = logging.getLogger(__name__)


def _may_see(request: Request, owner: str | None) -> bool:
    """The caller's own request, an unattributed one, or any request for an admin (as ``/v1/cancel``)."""
    return owner is None or owner == resolve_actor(request) or is_admin(request)


@router.get("/requests")
async def list_requests(request: Request) -> dict:
    engine_registry = request.app.state.registry
    _check_permission(request, "can_infer")
    tracker = get_request_tracker()
    data = [
        row
        for row in _requests(engine_registry)
        if _may_see(request, _row_owner(row, tracker))
    ]
    return {"object": "list", "data": data, "count": len(data)}


@router.get("/requests/{request_id}")
async def get_request(request_id: str, request: Request) -> dict:
    """State of one request by its ``X-Request-Id``: queued, prefill (tokens, %, ETA) or decode."""
    engine_registry = request.app.state.registry
    _check_permission(request, "can_infer")
    info = registry.get(request_id)
    if info is None or not _may_see(request, info.actor):
        raise HTTPException(
            status_code=404,
            detail=f"Request '{request_id}' not found or already completed",
        )
    row = progress_payload(info)
    row["model"] = served_model(
        engine_registry, getattr(info.gen, "model", None) or info.model
    )
    row["path"] = info.path
    row["stream"] = info.stream
    return {"object": "yunshu.request", **row}


@router.delete("/requests/{request_id}")
async def cancel_request(request_id: str, request: Request) -> dict:
    """Cancel a generation by the ``X-Request-Id`` the client sent (or the completion id)."""
    _check_permission(request, "can_infer")
    tracker = get_request_tracker()
    info = registry.get(request_id)
    owner = info.actor if info is not None else None
    owner = owner or tracker.get_owner(request_id)
    if not _may_see(request, owner):
        raise HTTPException(
            status_code=403, detail="cannot cancel another user's request"
        )
    if tracker.cancel(request_id):
        return {"object": "yunshu.request", "id": request_id, "status": "cancelled"}
    if info is not None:
        # Admitted but not yet handed to the engine (tokenizing, loading media).
        info.cancel_requested = True  # type: ignore[attr-defined]
        return {"object": "yunshu.request", "id": request_id, "status": "cancelling"}
    raise HTTPException(
        status_code=404,
        detail=f"Request '{request_id}' not found or already completed",
    )


def _row_owner(row: dict, tracker) -> str | None:
    """The actor of one ``/v1/requests`` row (tracked HTTP request first, else the generation's)."""
    info = registry.get(row["request_id"])
    return (info.actor if info is not None else None) or tracker.get_owner(
        row.get("engine_request_id") or row["request_id"]
    )
