"""Console admin: the search providers page.

- ``GET  /v1/yunshu/search/providers``  every provider with its licence, whether it is configured / enabled / in auto search, and live health
- ``POST /v1/yunshu/search/test``       one query through one provider ({provider, query}): rows, latency, error code

Keys are written through ``PATCH /v1/yunshu/config`` (secret settings are never echoed); this module only reads. A test never
returns more than five rows and never echoes a key. Needs ``admin``.
"""

from __future__ import annotations

import asyncio
import time

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from yunshu_engine import settings

from ..auth_guard import check_permission as _check_permission
from ..server_tools import catalog, metasearch
from ..server_tools.search import SearchError

router = APIRouter(tags=["yunshu-admin"])


_next_test: dict[str, float] = {}


class SearchTest(BaseModel):
    provider: str
    query: str = Field(default="Taipei weather", min_length=1, max_length=200)


@router.get("/yunshu/search/providers")
async def search_providers(request: Request) -> dict:
    _check_permission(request, "admin")
    return {
        "mode": settings.get("YUNSHU_WEB_SEARCH_PROVIDER"),
        "keyless": bool(settings.get("YUNSHU_WEB_KEYLESS")),
        "providers": catalog.provider_rows(),
    }


@router.post("/yunshu/search/test")
async def search_test(body: SearchTest, request: Request) -> dict:
    _check_permission(request, "admin")
    if body.provider not in {i.id for i in catalog.CATALOG}:
        raise HTTPException(404, "unknown search provider")
    prov = catalog.build_provider(body.provider)
    if prov is None:
        return {"ok": False, "ms": 0, "rows": [], "error": "not_configured"}
    # a test asks the source really, paused or not, at most once a second
    prov.by_hand = True
    wait = _next_test.get(body.provider, 0.0) - time.monotonic()
    _next_test[body.provider] = time.monotonic() + max(0.0, wait) + 1.0
    if wait > 0:
        await asyncio.sleep(wait)
    timeout = float(settings.get("YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT"))
    started = time.perf_counter()
    error = None
    failed: BaseException | None = None
    rows: list = []
    try:
        async with httpx.AsyncClient(
            trust_env=False, follow_redirects=False, timeout=timeout + 1
        ) as client:
            rows = await asyncio.wait_for(
                prov.search(body.query, limit=5, client=client), timeout
            )
    except SearchError as exc:
        error, failed = exc.code, exc
    except TimeoutError as exc:
        error, failed = "timeout", exc
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        error, failed = type(exc).__name__, exc
    reason, status = metasearch.failure(failed) if failed else (None, None)
    await asyncio.to_thread(metasearch.record_test, prov, failed)
    return {
        "ok": error is None and bool(rows),
        "ms": round((time.perf_counter() - started) * 1000),
        "rows": [{"title": r.title, "url": r.url} for r in rows[:5]],
        "error": error if error else (None if rows else "no_results"),
        "reason": reason if failed else (None if rows else "no_results"),
        "status": status,
        "retry_after": getattr(failed, "retry_after", None),
    }
