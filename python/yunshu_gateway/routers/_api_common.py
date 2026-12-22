"""Helpers the OpenAI / Anthropic routers share: the error body in either dialect, the can_infer check, ISO
timestamps, cursor paging, the bounded integer query parameter and the per-request token metrics."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from ..auth_guard import check_permission as _check_permission

logger = logging.getLogger(__name__)


def is_anthropic(request: Request) -> bool:
    return "anthropic-version" in request.headers


def error_response(
    request: Request,
    status: int,
    message: str,
    code: str | None = None,
    param: str | None = None,
    anthropic: bool | None = None,
) -> JSONResponse:
    if is_anthropic(request) if anthropic is None else anthropic:
        etype = {
            400: "invalid_request_error",
            401: "authentication_error",
            403: "permission_error",
            404: "not_found_error",
            409: "invalid_request_error",
            413: "request_too_large",
        }.get(status, "api_error")
        return JSONResponse(
            {"type": "error", "error": {"type": etype, "message": message}},
            status_code=status,
        )
    etype = "not_found_error" if status == 404 else "invalid_request_error"
    if status >= 500:
        etype = "server_error"
    return JSONResponse(
        {"error": {"message": message, "type": etype, "param": param, "code": code}},
        status_code=status,
    )


def auth(request: Request, anthropic: bool | None = None) -> JSONResponse | None:
    try:
        _check_permission(request, "can_infer")
    except HTTPException as exc:
        return error_response(
            request, exc.status_code, str(exc.detail), anthropic=anthropic
        )
    return None


def iso(ts: int | float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat().replace("+00:00", "Z")


def paginate_ids(
    items: list[dict], limit: int, after: str | None = None, before: str | None = None
) -> tuple[list[dict], bool]:
    """Cursor paging over an already ordered list. ``after`` = items following
    the cursor in list order, ``before`` = items preceding it."""
    ids = [x["id"] for x in items]
    if after is not None:
        if after not in ids:
            return [], False
        items = items[ids.index(after) + 1 :]
    elif before is not None:
        if before not in ids:
            return [], False
        items = items[: ids.index(before)]
        page = items[-limit:]
        return page, len(items) > limit
    return items[:limit], len(items) > limit


def int_param(
    request: Request, name: str, default: int, lo: int, hi: int
) -> int | JSONResponse:
    raw = request.query_params.get(name)
    if raw is None:
        return default
    try:
        v = int(raw)
    except ValueError:
        return error_response(request, 400, f"'{name}' must be an integer", param=name)
    if not lo <= v <= hi:
        return error_response(
            request, 400, f"'{name}' must be between {lo} and {hi}", param=name
        )
    return v


def record_metrics(prompt_tokens: int, completion_tokens: int) -> None:
    """Record token counts to the metrics middleware.

    Does NOT call ServerMetrics.record_request_complete: the engine already records it with the full detail
    (cached_tokens, prefill / generation durations, model_id). A duplicate call here (prompt / completion only,
    model_id="", durations 0) doubled total_requests and the token totals that feed billing and halved
    cache_efficiency_pct / throughput.
    """
    try:
        from ..middleware.metrics import get_metrics

        get_metrics().record_tokens(prompt_tokens, completion_tokens)
        get_metrics().record_inference()
    except Exception:
        logger.debug("metrics recording failed", exc_info=True)


def file_access_for(request: Request):
    """Context manager: file references in this request resolve only to files the caller may see."""
    from ..auth_guard import is_admin, resolve_owner
    from ..files_store import file_access

    return file_access(resolve_owner(request), is_admin(request))


def resolved_model_id(manager, model: str) -> str:
    """``model`` as the manager registers it (case, organisation prefix, alias), as the chat routes read it."""
    resolve = getattr(manager, "resolve_model_id", None)
    found = resolve(model) if model and callable(resolve) else None
    return found if isinstance(found, str) else model


async def load_media_engine(manager, model: str):
    """``manager.get_engine(model)`` for the media routes. None when no such model is registered (the route's 404);
    a load that failed says why: 507 for memory, 503 otherwise, as for a chat model (``registry.resolution_error``). Reporting every
    failure as "not found" hid the commonest one on a full Mac."""
    from yunshu_engine.exceptions import (
        MemoryError as EngineMemoryError,
    )
    from yunshu_engine.exceptions import (
        ModelLoadError,
        ServingPausedError,
    )
    from yunshu_engine.memory_admission import MemoryBusyError

    model = resolved_model_id(manager, model)
    try:
        return await manager.get_engine(model)
    except (ServingPausedError, MemoryBusyError):
        raise
    except (MemoryError, EngineMemoryError) as e:
        logger.error("loading %r: %s", model, e)
        raise HTTPException(
            status_code=507, detail=f"Not enough memory to load '{model}': {e}"
        ) from None
    except KeyError as e:
        entry_of = getattr(manager, "get_entry", None)
        if entry_of is None or entry_of(model) is None:
            return None
        failure: Exception = e
    except Exception as e:
        failure = e
    logger.error("loading %r failed", model, exc_info=failure)
    # load and missing-package errors are written for the user; others may name host paths
    why = (
        str(failure)
        if isinstance(failure, (ModelLoadError, ImportError))
        else type(failure).__name__
    )
    raise HTTPException(
        status_code=503, detail=f"Model '{model}' failed to load: {why}"
    ) from None
