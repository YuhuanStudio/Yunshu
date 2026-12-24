"""In-flight request list, poll and cancel."""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from yunshu_engine.request_tracker import get_request_tracker
from yunshu_engine.serving.work_scheduler import POLICY

from ...audit import resolve_actor
from ...auth_guard import check_permission as _check_permission
from ...auth_guard import is_admin
from ...x_yunshu import (
    cancel_by_id,
    progress_payload,
    registry,
    served_model,
    work_of,
)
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
    """State of one request by its ``X-Request-Id``: queued, prefill (tokens, %, ETA) or decode; for a picture, speech
    or a clip its row of the list."""
    engine_registry = request.app.state.registry
    _check_permission(request, "can_infer")
    info = registry.get(request_id)
    if info is None:
        tracker = get_request_tracker()
        for row in _requests(engine_registry):
            if row["request_id"] == request_id and _may_see(
                request, _row_owner(row, tracker)
            ):
                return {"object": "yunshu.request", **row}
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


class RequestChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    work: Literal["interactive", "background"] = Field(alias="class")


@router.patch("/requests/{request_id}")
async def change_request(
    request_id: str, body: RequestChange, request: Request
) -> dict:
    """Say of a waiting or running request that it can wait (``background``), or that it is wanted now again
    (``interactive``). It counts at once: a reply stops where it is and goes on from there when nothing interactive
    is served."""
    _check_permission(request, "can_infer")
    found = work_of(request_id)
    if found is None or not _may_see(request, found[1]):
        raise HTTPException(
            status_code=404,
            detail=f"Request '{request_id}' not found or already completed",
        )
    work, _ = found
    if body.work != work.name:
        if body.work == "background":
            # what an admin asks of somebody else's request is not for its client to lift
            mine = found[1] is None or found[1] == resolve_actor(request)
            work.lower("user" if mine else "admin")
        elif work.reason != "user" and not is_admin(request):
            # a client can only lower itself: what its key, its header or an admin said is not for it to lift
            raise HTTPException(
                status_code=403,
                detail="only an admin can make this request interactive: its API key, its header or an admin made it background",
            )
        else:
            work.change(POLICY.INTERACTIVE_PRIORITY)
    return {"object": "yunshu.request", "id": request_id, "class": work.name}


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
    if (status := cancel_by_id(request_id)) is not None:
        return {"object": "yunshu.request", "id": request_id, "status": status}
    raise HTTPException(
        status_code=404,
        detail=f"Request '{request_id}' not found or already completed",
    )


def _row_owner(row: dict, tracker) -> str | None:
    """The actor of one ``/v1/requests`` row (tracked HTTP request first, else the generation's)."""
    found = work_of(row["request_id"])
    return (found[1] if found is not None else None) or tracker.get_owner(
        row.get("engine_request_id") or row["request_id"]
    )
