"""Health, readiness, liveness and version routes, plus the shutdown state machine they report."""

from __future__ import annotations

import logging
import subprocess
import time
from functools import lru_cache
from typing import cast

from fastapi import APIRouter, Request

from yunshu_engine.version import yunshu_version

logger = logging.getLogger(__name__)

router = APIRouter()


# Shutdown state machine (RUNNING -> REQUESTED -> SHUTTING_DOWN); the lifespan sets ``app.state.server_state``.
class ServerState:
    RUNNING = "running"
    REQUESTED = "shutdown_requested"
    SHUTTING_DOWN = "shutting_down"


@lru_cache(maxsize=1)
def total_uma_bytes() -> int:
    """hw.memsize, read once (no sysctl per request); 0 when it cannot be read."""
    try:
        return int(
            subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        )
    except Exception:
        return 0


@router.get("/health")
async def health(request: Request) -> dict:
    # SECURITY: /health is in PUBLIC_PATHS (auth never runs), so it must NOT
    # leak internal state to an unauthenticated caller. It previously returned full
    # engine.get_stats() (loaded model IDs, queue depth), model_manager + memory_
    # enforcer memory figures, server-metrics snapshot, and MCP/registry internals —
    # reconnaissance for any anonymous probe. Reduce to a minimal liveness payload
    # (status + engine-loaded bool + server_state + uptime). The rich detail is
    # available, properly gated, via the authenticated /api/v1/monitoring/* router.
    registry = request.app.state.registry
    engine = registry.get_engine()
    _loaded = bool(getattr(engine, "is_loaded", False)) if engine else False
    if not _loaded:
        # Multi-model mode has no global engine — report loaded when the model
        # manager holds any loaded model (mirrors /health/ready), else /health
        # reported loaded=false despite serving models.
        try:
            _mgr = registry.model_manager
            if _mgr is not None and any(
                getattr(e, "is_loaded", False) for e in _mgr.list_entries()
            ):
                _loaded = True
        except Exception:
            pass
    started = getattr(request.app.state, "startup_time", 0.0)
    result = {
        "status": "ok",
        "engine": {"loaded": _loaded},
        "server_state": getattr(request.app.state, "server_state", ServerState.RUNNING),
        "uptime_seconds": round(time.monotonic() - started, 1) if started > 0 else 0,
    }
    try:
        _mgr = registry.model_manager
        _p = _mgr.paused if _mgr is not None else None
    except Exception:
        _p = None
    if _p is not None:
        # Up, but inference is paused for maintenance (no model or path detail on this public route)
        result["serving"] = "paused"
    return result


def load_error_code(text: str) -> str:
    """A coarse, path-free class for a model load failure."""
    low = text.lower()
    if "timed out" in low:
        return "load_timeout"
    if "not found" in low:
        return "model_not_found"
    if "memory" in low:
        return "out_of_memory"
    if "damaged" in low or "incomplete" in low:
        return "weights_damaged"
    return "load_failed"


def _may_see_detail(request: Request) -> bool:
    """Loopback operator, the static token, or a valid API key."""
    from .local_operator import local_operator

    if local_operator(request):
        return True
    h = request.headers
    auth = h.get("authorization", "")
    token = auth[7:] if auth.startswith("Bearer ") else h.get("x-api-key", "")
    if not token:
        return False
    from yunshu_common.token_compare import tokens_equal
    from yunshu_engine import settings

    from .security import key_store

    static = settings.get("YUNSHU_AUTH_TOKEN") or ""
    if static and tokens_equal(token, static):
        return True
    try:
        key_store.get_store().authenticate(token)
        return True
    except Exception:  # noqa: BLE001 - any failure: not authenticated
        return False


@router.get("/health/ready")
async def readiness(request: Request) -> dict:
    """Readiness probe — is the server ready to accept traffic?"""
    registry = request.app.state.registry
    engine = registry.get_engine()
    manager = registry.model_manager

    # Use app.state for server state (reliable across TestClient
    # instances that may not trigger lifespan in Starlette 1.0+)
    current_state = getattr(request.app.state, "server_state", ServerState.RUNNING)

    checks = {}
    ready = True

    # Check if shutting down (check BEFORE other checks so we
    # report not-ready immediately during shutdown drain)
    checks["not_shutting_down"] = current_state == ServerState.RUNNING
    if current_state != ServerState.RUNNING:
        ready = False

    # Check if at least one model is loaded
    has_loaded_model = False
    registered = 0
    try:
        if manager is not None:
            for entry in manager.list_entries():
                registered += 1
                if getattr(entry, "is_loaded", False):
                    has_loaded_model = True
        elif engine and getattr(engine, "is_loaded", False):
            has_loaded_model = True
    except Exception:
        logger.debug("model_loaded check failed", exc_info=True)
        has_loaded_model = False

    paused = getattr(manager, "paused", None) if manager is not None else None
    checks["serving_not_paused"] = paused is None
    if paused is not None:
        ready = False
    checks["model_loaded"] = has_loaded_model
    # Multi-model mode loads on demand (chat, responses, messages, ... load the model a request
    # names): a server with registered models and nothing loaded yet is ready to serve. It
    # answered 503 until the first request, so a service manager waiting for readiness never
    # saw it come up.
    on_demand = manager is not None and registered > 0
    if on_demand:
        checks["models_registered"] = registered
    if not has_loaded_model and not on_demand:
        ready = False

    # Check GPU memory available (uses cached UMA size)
    try:
        import mlx.core as mx

        active = mx.get_active_memory()
        total_uma = total_uma_bytes()
        if total_uma > 0:
            mem_pct = active / total_uma
            checks["gpu_memory_ok"] = mem_pct < 0.95
            if mem_pct >= 0.95:
                ready = False
        else:
            checks["gpu_memory_ok"] = True
    except Exception:
        logger.debug("gpu memory check failed in readiness probe", exc_info=True)
        checks["gpu_memory_ok"] = True

    # K8s / load-balancer readiness probes key off the HTTP STATUS CODE,
    # not the JSON body. Returning a plain dict made FastAPI emit 200 even when
    # ready=False (no model loaded / GPU ≥95% / draining), so the LB kept routing
    # traffic to a dead/OOM/shutting-down node. Return 503 when not ready.
    from fastapi.responses import JSONResponse as _JSONResponse

    content: dict = {"ready": ready, "checks": checks}
    load_error = getattr(request.app.state, "load_error", None)
    if not ready and not has_loaded_model and load_error:
        # Public route: the model path and exception text go only to the local operator or an authenticated caller.
        content["reason_code"] = load_error_code(load_error)
        if _may_see_detail(request):
            content["reason"] = load_error
    return cast(dict, _JSONResponse(status_code=200 if ready else 503, content=content))


@router.get("/health/live")
async def liveness(request: Request) -> dict:
    """Liveness probe — is the server alive?"""
    current_state = getattr(request.app.state, "server_state", ServerState.RUNNING)
    return {"alive": True, "state": current_state}


@router.get("/version")
async def version() -> dict:
    """Server version and configured gateway extensions."""
    from yunshu_engine import settings

    return {
        "version": yunshu_version(),
        "service": "yunshu",
        "description": "Local LLM / VLM inference engine for Apple Silicon",
        "features": {
            "schema_version": 1,
            "progress": {
                "sse_comments": float(settings.get("YUNSHU_PROGRESS_INTERVAL_S")) > 0,
                "interval_s": float(settings.get("YUNSHU_PROGRESS_INTERVAL_S")),
            },
            "requests": {
                "path": "/v1/requests",
                "poll": True,
                "cancel": True,
                "update": True,
            },
            "leases": {"path": "/v1/yunshu/leases", "admin_required": True},
            "server_tools": {
                "web_search": settings.get("YUNSHU_WEB_SEARCH_PROVIDER") != "none",
                "code_execution": bool(settings.get("YUNSHU_CODE_EXECUTION")),
            },
            "event_stream": {"path": "/v1/yunshu/events", "transport": "sse"},
        },
    }
