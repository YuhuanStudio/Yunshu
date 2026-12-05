"""APC cache view and console clear."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

from fastapi import APIRouter, HTTPException, Query, Request

from ...auth_guard import check_permission as _check_permission
from ...console_contracts import CacheClear, CacheView

if TYPE_CHECKING:
    from ...registry import EngineRegistry

router = APIRouter(tags=["yunshu"])

logger = logging.getLogger(__name__)

# How long a console cache clear waits for a just-finished request's lease before it answers 409.
_CLEAR_SETTLE_S = 2.0


PAGE_DEFAULT = 500  # entries per answer; ``count`` is always the total
PAGE_MAX = 5000


async def _cache_data(
    registry: EngineRegistry, limit: int = PAGE_DEFAULT, offset: int = 0
) -> dict:

    from yunshu_engine.engine_work import run_unowned

    from ..monitoring import _collect_engines

    def collect() -> dict:
        entries: list[dict] = []
        events: list[dict] = []
        models: list[str] = []
        for model, engine in _collect_engines(registry):
            apc = getattr(engine, "_apc_backend", None)
            fn = getattr(apc, "console_snapshot", None)
            if callable(fn):
                snap = fn()
                models.append(model)
                entries.extend({"model": model, **row} for row in snap["entries"])
                events.extend({"model": model, **row} for row in snap["events"])
        # a stable order, so pages do not skip or repeat rows
        entries.sort(
            key=lambda row: (row["model"], row.get("tier", ""), row.get("id", ""))
        )
        return {
            "object": "yunshu.cache",
            "data": entries[offset : offset + limit],
            "count": len(entries),
            "offset": offset,
            "limit": limit,
            "events": sorted(events, key=lambda row: row["t"], reverse=True)[:512],
            "event_capacity": 512,
            "models": models,
            "scope": "apc",
        }

    return cast(dict, await run_unowned(collect))


@router.get("/yunshu/cache", response_model=CacheView)
async def cache_entries(
    request: Request,
    limit: int = Query(PAGE_DEFAULT, ge=1, le=PAGE_MAX),
    offset: int = Query(0, ge=0),
) -> dict:
    """A page of APC entries (``count`` is the total) and bounded lifecycle events; no prompt tokens are exposed."""
    registry = request.app.state.registry
    _check_permission(request, "can_manage_models")
    return await _cache_data(registry, limit, offset)


@router.post("/yunshu/cache/clear", response_model=CacheClear)
async def clear_resident_apc(request: Request) -> dict:
    """Resident clear (console): empty every loaded model's in-memory APC; persistent SSD files remain usable.

    Contract: every engine must be proven idle (409 otherwise, after a short settle that also stops parked retries);
    the held reply is DISCARDED, not stored, and the warm in-flight work is cleared so nothing refills the cache. The
    tier clear in ``admin_cache.py`` (``clear_apc_tiers``) differs on purpose: it releases and stores the held reply
    and needs no idle proof."""
    registry = request.app.state.registry
    import asyncio

    from yunshu_engine.engine_work import run_unowned

    from ..monitoring import _collect_engines

    _check_permission(request, "can_manage_models")
    engines = list(_collect_engines(registry))
    from yunshu_engine.request_tracker import current_request_id

    request_id = current_request_id.get()

    def busy(engine) -> bool:
        active = getattr(engine, "has_active_requests", None)
        return not callable(active) or bool(active())

    async def settle() -> None:
        # A finished request releases its lease when its worker exits, a few loop ticks after the
        # response is sent, so a clear sent right after it must wait for that, not answer 409.
        loop = asyncio.get_running_loop()
        # a generation parked for a retry to adopt (up to its 120 s window) has no client: a clear is the owner's
        # decision to wipe state, so stop those instead of answering 409 for as long as they decode
        from yunshu_engine.orphan_adoption import get_registry

        get_registry().cancel_all()
        deadline = loop.time() + _CLEAR_SETTLE_S
        while any(busy(engine) for _, engine in engines) and loop.time() < deadline:
            await asyncio.sleep(0.05)

    def clear():
        # Recheck on the same executor as generation before touching the pool.
        for model, engine in engines:
            if busy(engine):
                holders = getattr(engine, "active_lease_holders", lambda: [])()
                logger.warning(
                    "cache clear refused: %s not idle, held by %s", model, holders
                )
                raise HTTPException(
                    409,
                    f"Model {model} cannot be proven idle"
                    + (f" (held by: {'; '.join(holders)})" if holders else ""),
                )
        cleared = []
        for model, engine in engines:
            apc = getattr(engine, "_apc_backend", None)
            # the finished reply held for its follow-up is stored by an idle timer after the request: drop it
            # first, or it refills the cache right after this clear
            discard = getattr(
                getattr(engine, "_batch_runner", None), "discard_held_decode", None
            )
            if callable(discard):
                discard()
            if apc is not None:
                # Warm inflight work must settle before removal, otherwise it can
                # repopulate the resident cache after a successful clear.
                warm = getattr(apc, "warm", None)
                if warm is not None:
                    warm.clear()
                observation = getattr(apc, "observation", None)
                if observation is not None:
                    observation.request_id = request_id
                apc.clear()
                if observation is not None:
                    observation.request_id = None
                cleared.append(model)
        return {
            "object": "yunshu.cache.clear",
            "models": cleared,
            "scope": "resident_apc",
            "persistent_cleared": False,
        }

    await settle()
    return cast(dict, await run_unowned(clear))
