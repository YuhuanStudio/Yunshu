"""Leases of jobs outside the server (internal: gpuq is the first client; the interface may still change).

``POST /v1/yunshu/leases {"label", "bytes", "pid", "gpu", "quiet"}`` asks for memory for the process tree of ``pid``; the
job allocates once the answer is ``granted``. ``GET /v1/yunshu/leases/{id}?wait=25&seen=<mark>`` answers when the lease is
no longer what the ``mark`` of an earlier answer names.
``GET /v1/yunshu/leases/check`` says whether such a job would be granted now, and ``PUT …/hold`` stops the job for its client.
``DELETE`` gives it back. The server signals these processes, so only this Mac may ask, with an admin key when the server
has keys.
"""

from __future__ import annotations

import asyncio
import time

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from yunshu_engine import settings
from yunshu_engine.external_jobs import ExternalJobs, Lease

from ...auth_guard import check_permission
from ...local_operator import local_operator
from ...security import key_store

router = APIRouter(tags=["yunshu"])

POLL_S = 0.1


class LeaseRequest(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    bytes: int = Field(ge=0)
    pid: int = Field(gt=1)
    gpu: bool = False
    quiet: bool = False
    waits: bool = False  # the process stopped itself; the grant continues it


def _jobs(request: Request) -> ExternalJobs:
    if not local_operator(request):
        raise HTTPException(403, "Job leases are for programs on this Mac only")
    check_permission(request, "admin")
    keyed = settings.get("YUNSHU_AUTH_TOKEN") or key_store.get_store().has_keys()
    if (
        keyed
        and not settings.get_bool("YUNSHU_AUTH_DISABLED")
        and getattr(request.state, "principal", None) is None
    ):
        raise HTTPException(401, "Job leases need an admin key")
    leases = getattr(request.app.state, "job_leases", None)
    if leases is None:
        raise HTTPException(503, "The server is still starting")
    jobs: ExternalJobs = leases.jobs
    return jobs


def _never(request: Request, nbytes: int) -> str | None:
    """Why a job of this size can never run here; None: it can, at some time."""
    most = request.app.state.job_leases.most_bytes()
    if most is None or nbytes <= most:
        return None
    return (
        f"A job of {nbytes / 2**30:.1f} GiB never fits: "
        f"this Mac can give at most {most / 2**30:.1f} GiB"
    )


def _get(jobs: ExternalJobs, lease_id: str) -> Lease:
    lease = jobs.get(lease_id)
    if lease is None:
        raise HTTPException(404, f"Lease '{lease_id}' not found")
    return lease


@router.get("/yunshu/leases")
async def list_leases(request: Request) -> dict:
    return {"object": "list", "data": [x.public() for x in _jobs(request).leases()]}


@router.post("/yunshu/leases", status_code=201)
async def ask_lease(body: LeaseRequest, request: Request) -> dict:
    jobs = _jobs(request)
    if (never := _never(request, body.bytes)) is not None:
        raise HTTPException(400, never)
    try:
        lease = await asyncio.to_thread(
            lambda: jobs.ask(
                body.label,
                body.bytes,
                body.pid,
                gpu=body.gpu,
                quiet=body.quiet,
                waits=body.waits,
            )
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    request.app.state.job_leases.look_now()
    return lease.public()


@router.get("/yunshu/leases/check")
async def check_lease(
    request: Request, bytes: int, gpu: bool = False, quiet: bool = False
) -> dict:
    jobs = _jobs(request)
    loop = request.app.state.job_leases
    if (never := _never(request, bytes)) is not None:
        return {"granted": False, "reason": never, "memory": True, "never": True}

    def ask() -> dict:
        host = loop.look()
        why = jobs.check(bytes, gpu=gpu, quiet=quiet, host=host)
        short = bytes > host.room()
        return {"granted": why is None, "reason": why, "memory": short, "never": False}

    # a signal holds the lock while ``ps`` runs: not on the event loop, every stream would stand still with it
    return await asyncio.to_thread(ask)


@router.put("/yunshu/leases/{lease_id}/hold")
async def hold_lease(lease_id: str, request: Request, on: bool = True) -> dict:
    jobs = _jobs(request)
    lease = _get(jobs, lease_id)
    if not await asyncio.to_thread(jobs.hold, lease_id, on):
        raise HTTPException(409, f"Lease '{lease_id}' is {lease.state}, not granted")
    return lease.public()


@router.get("/yunshu/leases/{lease_id}")
async def get_lease(
    lease_id: str, request: Request, wait: float = 0.0, seen: str | None = None
) -> dict:
    lease = _get(_jobs(request), lease_id)
    end = time.monotonic() + min(max(wait, 0.0), 60.0)
    before = seen or lease.mark()
    while lease.mark() == before and time.monotonic() < end:
        await asyncio.sleep(POLL_S)
    return lease.public()


@router.delete("/yunshu/leases/{lease_id}")
async def release_lease(lease_id: str, request: Request) -> dict:
    jobs = _jobs(request)
    lease = _get(jobs, lease_id)
    await asyncio.to_thread(jobs.release, lease_id)
    return lease.public()
