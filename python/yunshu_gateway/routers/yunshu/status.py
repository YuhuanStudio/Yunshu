"""Server state, request, history, memory and host views (read-only)."""

from __future__ import annotations

import logging
import os
import time

from fastapi import APIRouter, HTTPException, Query, Request

from yunshu_engine import engagement, fallbacks, model_offer, settings
from yunshu_engine.version import yunshu_version

from ...auth_guard import actor as _caller
from ...auth_guard import check_permission as _check_permission
from ...auth_guard import is_admin
from ...console_contracts import HistoryPage, SpecAggregate
from ...draft_watch import watch as draft_watch
from ...job_leases import long_waits
from ...ownership import may_access
from ...x_yunshu import BOOT_ID, live_decode_rate, recent_rates, registry
from .snapshot import (
    STARTED,
    _gpu_busy,
    _memory,
    _models,
    _observe_on,
    _orphans,
    _requests,
)

router = APIRouter(tags=["yunshu"])

logger = logging.getLogger(__name__)


def _gen_owner(row: dict) -> str | None:
    """The owner the request tracker recorded for a generation that has no tracked HTTP record."""
    from yunshu_engine.request_tracker import get_request_tracker

    tracker = get_request_tracker()
    return (
        tracker.get_owner(row.get("request_id") or "")
        if hasattr(tracker, "get_owner")
        else None
    )


@router.get("/yunshu/status")
async def status(request: Request) -> dict:
    """Everything an operator or a client wants to know before sending a big request."""
    engine_registry = request.app.state.registry
    _check_permission(request, "can_infer")
    reqs = _requests(engine_registry)
    phases: dict[str, int] = {}
    for r in reqs:
        # one that stands still for others is in no phase now, whatever it was doing
        phase = "waiting" if r.get("queue_reason") == "background" else r["phase"]
        phases[phase] = phases.get(phase, 0) + 1
    # Throughput is the text engine's: other modalities report their rates per model (activity), and their
    # embedding tokens or characters must not inflate the token counts.
    window = [r for r in registry.recent(60.0) if r.get("modality") in (None, "text")]
    live = 0.0
    for info in registry.active():
        st = info.stats
        if st is not None and st.phase == "decode" and st.t_last > st.t_first:
            live += live_decode_rate(info) or 0.0
    rates = recent_rates()
    state = getattr(request.app.state, "server_state", "running")
    caller, admin = _caller(request)
    own_ids = {
        i.request_id for i in registry.active() if may_access(i.actor, caller, admin)
    }
    live_ids = {i.request_id for i in registry.active()}
    last = registry.last()
    manager = engine_registry.model_manager
    paused = getattr(manager, "paused", None)
    left_out = (
        (await model_offer.lists(manager)).left_out if manager is not None else {}
    )
    view = {
        "object": "yunshu.status",
        "version": yunshu_version(),
        # The finished-request ring's cursor: a reader asks ``requests/recent`` only when it moved.
        "boot_id": BOOT_ID,
        "requests_seq": registry.latest_seq,
        "state": str(getattr(state, "value", state)),
        # A maintenance pause: the process is up but every inference request is refused with 503.
        "serving_paused": {k: paused[k] for k in ("reason", "since", "retry_after_s")}
        if paused
        else None,
        # The address this server was told to bind; null when nothing said (then it is not known here).
        "bind_host": settings.get("YUNSHU_HOST")
        if settings.is_set("YUNSHU_HOST")
        else None,
        "uptime_s": round(time.monotonic() - STARTED, 1),
        "pid": os.getpid(),
        "observe": _observe_on(),
        "load_error": getattr(request.app.state, "load_error", None),
        "models": _models(engine_registry, reqs, left_out),
        # directories no list shows, and why (the console's model page says so)
        "left_out": [
            {"id": name, "reason": reason, "detail": detail}
            for name, (reason, detail) in sorted(left_out.items())
        ],
        "memory": _memory(),
        "requests": {
            "active": len(reqs),
            "queued": phases.get("queued", 0),
            "prefill": phases.get("prefill", 0),
            "decode": phases.get("decode", 0),
            # they can wait and do, for interactive requests; part of ``active``, not of the three above
            "waiting": phases.get("waiting", 0),
            # the counts above are the whole server's; the rows are the caller's own (admin: all)
            "items": [
                r
                for r in reqs
                if admin
                or r.get("request_id") in own_ids
                or r.get("request_id") not in live_ids
                and may_access(_gen_owner(r), caller, admin)
            ],
            "finished_dropped": registry.dropped,
        },
        # background work that has made no progress for an hour (job_leases.long_waits)
        "long_waits": long_waits(leases.jobs)
        if (leases := getattr(request.app.state, "job_leases", None))
        else [],
        "last": last if last and may_access(last.get("actor"), caller, admin) else None,
        "orphans": _orphans(),
        "drafter_alarms": draft_watch.alarms(),
        "gpu": _gpu_busy(engine_registry),
        # {name: {count, last_ms}}: proof an optimization ran (yunshu_engine/engagement.py)
        "optimizations": engagement.snapshot(),
        # {kind: count} of every step down to a slower path, admin only. The first cause stays out: an exception text can
        # hold a schema, a file name or a path of the user (it is in the log and /monitoring/kernel-fallbacks)
        "fallbacks": {k: v["count"] for k, v in fallbacks.counts().items()},
        "throughput": {
            "window_s": 60,
            "requests": len(window),
            "prompt_tokens": sum(r["prompt_tokens"] for r in window),
            "completion_tokens": sum(r["completion_tokens"] for r in window),
            "live_decode_tps": round(live, 1) if live else None,
            "cold_prefill_tps": rates["prefill_tps"],
            "window_decode_tps": rates["decode_tps"],
        },
    }
    return view if is_admin(request) else _for_client(view)


def _for_client(view: dict) -> dict:
    """What a key without the admin scope needs: the models, the load and its own requests. Not the machine's
    process id, addresses, engine internals or error texts (they carry paths)."""
    failed = "a model failed to load"
    return {
        **view,
        "pid": None,
        "bind_host": None,
        "orphans": {},
        "gpu": {},
        "optimizations": {},
        "fallbacks": {},
        "long_waits": [],
        "load_error": failed if view["load_error"] else None,
        "models": [
            {**m, "error": failed} if m.get("error") else m for m in view["models"]
        ],
    }


@router.get("/yunshu/requests/recent")
async def recent_requests(
    request: Request,
    limit: int = 100,
    model: str | None = None,
    since: float | None = None,
    after_seq: int | None = Query(None, ge=0),
) -> dict:
    """Finished requests, newest first (the 512-entry ring), each with ``offsets_ms``: the
    phase timestamps (arrive, admit, first token, last token, done) in ms after arrival."""
    _check_permission(request, "can_infer")
    if not 1 <= limit <= 512:
        raise HTTPException(400, "limit must be between 1 and 512")
    rows, latest = registry.recent_cursor(
        limit=limit, model=model, since=since, after_seq=after_seq
    )
    caller, admin = _caller(request)
    if not admin:  # an infer key sees its own finished requests, not the other keys'
        rows = [r for r in rows if may_access(r.get("actor"), caller, admin)]
    return {
        "object": "list",
        "data": rows,
        "count": len(rows),
        "capacity": 512,
        # Finished rows pushed out of the full ring since start (oldest dropped first).
        "dropped": registry.dropped,
        # Rows between the reader's ``after_seq`` and the oldest row still in the ring: lost to this reader.
        "missed": registry.missed_since(after_seq)
        if admin and model is None and since is None
        else None,
        # The cursor: a reader keeps ``latest_seq`` and asks for ``after_seq`` next time;
        # a changed ``boot_id`` means the engine restarted and the sequence started over.
        "boot_id": BOOT_ID,
        "latest_seq": latest,
    }


@router.get("/yunshu/history")
async def history(
    request: Request,
    since: float | None = None,
    step: float | None = Query(None, ge=0),
) -> dict:
    """Columnar samples (``t`` epoch seconds plus one array per field), oldest first. ``since``
    keeps rows newer than that epoch; ``step`` averages them into buckets of that many seconds."""
    _check_permission(request, "can_manage_models")
    from ... import history as _history

    sampler = _history.get()
    if sampler is None:
        return {
            "object": "yunshu.history",
            "enabled": False,
            "interval_s": None,
            "ring": {"capacity": 0, "rows": 0, "bytes": 0},
            "fields": list(_history.FIELDS),
            "series": {"t": [], **{f: [] for f in _history.FIELDS}},
        }
    return {"enabled": True, **sampler.payload(since, step)}


@router.get("/yunshu/memory")
async def memory_ledger(request: Request) -> dict:
    """Unified memory by owner (weights, prefix cache, MLX cache, residual), peak, limits and
    OS pressure / swap. Every figure comes from a counter; unknown is null."""
    engine_registry = request.app.state.registry
    _check_permission(request, "can_manage_models")
    from ... import memory_ledger as _ledger

    return _ledger.collect(
        engine_registry.model_manager,
        engine_registry.get_engine(),
        engine_registry.display_model_id,
    )


@router.get("/yunshu/host")
async def host(request: Request) -> dict:
    """CPU-only thermal, power, OS memory pressure and swap; cached for 15 seconds.

    Unsupported probes return state=unknown with a reason. No root or MLX required.
    """
    import asyncio

    from ...host_state import snapshot

    # A read like status/memory/config: open on the loopback console with no token configured,
    # token-gated once one is set (it used to 401 every poll for a token-less console).
    _check_permission(request, "can_manage_models")
    return await asyncio.to_thread(snapshot)


@router.get("/yunshu/requests/history", response_model=HistoryPage)
async def request_history(
    request: Request, limit: int = 50, before: str | None = None
) -> dict:
    """Metadata-only cursor pages over the opt-in, rotated serve log."""
    import asyncio

    from yunshu_engine import settings

    from ...serve_log import get_log

    _check_permission(request, "can_manage_models")
    if not 1 <= limit <= 512:
        raise HTTPException(400, "limit must be between 1 and 512")
    log = get_log()
    if log is None:
        return {
            "object": "list",
            "enabled": False,
            "data": [],
            "count": 0,
            "next_cursor": None,
        }
    try:
        return await asyncio.to_thread(
            log.history,
            limit=limit,
            before=before,
            retention_days=settings.get_int("YUNSHU_SERVE_LOG_RETENTION_DAYS") or 0,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@router.get("/yunshu/spec-decode", response_model=SpecAggregate)
async def speculative_metrics(request: Request) -> dict:
    """VLM MTP/DFlash lifetime counters, including accepted/drafted per depth."""
    _check_permission(request, "can_manage_models")
    from yunshu_engine.spec_metrics import snapshot

    return snapshot()
