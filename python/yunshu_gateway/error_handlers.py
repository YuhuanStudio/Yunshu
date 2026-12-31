"""Exception handlers of the gateway app: OpenAI-shaped errors, Anthropic-shaped on /v1/messages."""

from __future__ import annotations

import contextlib
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from yunshu_engine.context_budget import ContextBudgetError, EmptyPromptError

from .error_envelope import ANTHROPIC_PATHS
from .error_hints import add_hint

logger = logging.getLogger(__name__)


def _metal_compiler_in_chain(
    exc: BaseException | None, _depth: int = 0, _seen: set | None = None
) -> bool:
    """True when the exception or its ``__cause__``/``__context__`` chain names
    MTLCompilerService — the Metal shader compiler daemon crashing surfaces through MLX/Metal
    errors whose text (or cause) carries the daemon's name; omlx 323442a7 walks the same chain
    to answer 503 instead of a generic 500."""
    if exc is None or _depth > 10:
        return False
    seen = _seen if _seen is not None else set()
    if id(exc) in seen:
        return False  # a cyclic __context__ chain ends the walk
    seen.add(id(exc))
    if "MTLCompilerService" in f"{type(exc).__name__}: {exc}":
        return True
    return _metal_compiler_in_chain(
        exc.__cause__, _depth + 1, seen
    ) or _metal_compiler_in_chain(exc.__context__, _depth + 1, seen)


def _cache_owners(registry: object) -> list[object]:
    """Every loaded engine whose cache can answer, the one the request named first.

    A Metal live-buffer refusal counts buffers for the whole process, not for one model, so one
    engine's idle checkpoints cannot clear another's: with several models loaded every loaded cache
    has to give its idle checkpoints back, or the refusal stands. The engine the request named leads
    (so the one that raised is released first); the pinned engine and every loaded entry follow."""
    from yunshu_engine.request_tracker import current_request_info

    out: list[object] = []

    def add(engine: object) -> None:
        if engine is not None and not any(engine is seen for seen in out):
            out.append(engine)

    model = getattr(current_request_info.get(), "model", None)
    if model:
        with contextlib.suppress(Exception):  # an unknown name still gets its 507
            add(registry.engine_if_loaded(registry.canonical_id(model)))  # type: ignore[attr-defined]
    add(getattr(registry, "engine", None))
    manager = getattr(registry, "model_manager", None)
    if manager is not None:
        for entry in manager.list_entries():
            if getattr(entry, "is_loaded", False):
                add(getattr(entry, "engine", None))
    return out


def _fold_gave(total: dict | None, one: dict) -> dict:
    """One engine's answer folded into the running total, on the keys the 507 log line reads."""
    if total is None:
        total = {
            "dropped": 0,
            "idle": 0,
            "buffers_before": 0,
            "buffers_after": 0,
            "engines": 0,
        }
    for key in ("dropped", "idle", "buffers_before", "buffers_after"):
        value = one.get(key)
        if isinstance(value, int):
            total[key] += value
    total["engines"] += 1
    return total


async def _give_idle_cache_back(request: Request) -> dict | None:
    """Every loaded engine's cache gives its idle checkpoints back, or None when none could.

    On the MLX thread like every other cache call, and unowned: the request that raised is over, so
    there is no lease to hold, and a cache that cannot be reached (no engine, a test double, the ANE
    path) must not turn a 507 into a 500 — one engine that raises leaves the rest asked."""
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        return None
    from yunshu_engine.engine_work import run_unowned

    gave: dict | None = None
    for engine in _cache_owners(registry):
        fn = getattr(engine, "apc_release_idle", None)
        if not callable(fn):
            continue
        try:
            one: dict | None = await run_unowned(fn)
        except Exception:  # noqa: BLE001
            logger.debug(
                "idle cache release after a live-buffer refusal failed", exc_info=True
            )
            continue
        if one:
            gave = _fold_gave(gave, one)
    return gave


def install_error_handlers(app: FastAPI) -> None:
    # ── Custom exception handlers for consistent error formats ──

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        """Return OpenAI-format errors for validation failures.

        Anthropic endpoints (/v1/messages, /messages) get Anthropic format instead.
        """
        errors = exc.errors()
        first_loc = [str(x) for x in (errors[0].get("loc", []) if errors else [])]
        if first_loc and first_loc[0] == "body":
            first_loc = first_loc[1:]
        param = ".".join(first_loc) or None
        messages = []
        for err in errors:
            loc = ".".join(str(x) for x in err.get("loc", []))
            msg = err.get("msg", "Invalid request")
            messages.append(f"{loc}: {msg}" if loc else msg)
        detail = "; ".join(messages)

        # Anthropic endpoints: return Anthropic error format
        path = request.url.path
        if path in ANTHROPIC_PATHS:
            return JSONResponse(
                status_code=400,
                content={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": detail,
                    },
                },
            )

        # Default: OpenAI error format
        return JSONResponse(
            status_code=400,
            content={
                "error": add_hint(
                    {
                        "message": detail,
                        "type": "invalid_request_error",
                        "param": param,
                        "code": "validation_error",
                    },
                    400,
                    getattr(request.state, "request_id", None),
                )
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        """Ensure all HTTP errors follow the correct format for the endpoint."""
        path = request.url.path
        if path.startswith("/tavily/"):
            message = (
                exc.detail.get("error", "Internal Server Error")
                if isinstance(exc.detail, dict)
                else str(exc.detail)
            )
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": {"error": message}},
                headers=exc.headers,
            )

        # Anthropic endpoints: return Anthropic error format
        if path in ANTHROPIC_PATHS:
            error_type = {
                401: "authentication_error",
                403: "permission_error",
                404: "not_found_error",
                413: "request_too_large",
                429: "rate_limit_error",
                500: "api_error",
                503: "overloaded_error",
                529: "overloaded_error",
            }.get(exc.status_code, "invalid_request_error")
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "type": "error",
                    "error": {
                        "type": error_type,
                        "message": str(exc.detail),
                    },
                },
            )

        # Default: OpenAI error format with code field
        error_type = (
            "invalid_request_error" if exc.status_code < 500 else "server_error"
        )
        _code_map = {
            400: "bad_request",
            401: "authentication_required",
            403: "permission_denied",
            404: "model_not_found",
            409: "conflict",
            413: "request_too_large",
            429: "rate_limit_exceeded",
            500: "internal_server_error",
            503: "service_unavailable",
        }
        error_code = _code_map.get(exc.status_code)
        if exc.status_code == 404 and str(exc.detail) == "Not Found":
            error_code = "not_found"  # unknown route, not an unknown model
        if exc.status_code == 400 and "exceeds max context window" in str(exc.detail):
            error_code = "context_length_exceeded"
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": add_hint(
                    {
                        "message": str(exc.detail),
                        "type": error_type,
                        "param": None,
                        "code": error_code,
                    },
                    exc.status_code,
                    getattr(request.state, "request_id", None),
                )
            },
            headers=getattr(exc, "headers", None),
        )

    from .wire.request import RequestError

    @app.exception_handler(RequestError)
    async def request_field_handler(request: Request, exc: RequestError):
        """A field a parser could not read: the client's error, in the endpoint's own shape."""
        return await http_error_handler(request, StarletteHTTPException(400, str(exc)))

    from yunshu_engine.context_budget import ContextBudgetError

    @app.exception_handler(ContextBudgetError)
    async def context_budget_handler(request: Request, exc: ContextBudgetError):
        """The system messages plus the latest user turn do not fit: a client error."""
        if request.url.path in ANTHROPIC_PATHS:
            content = {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": str(exc)},
            }
        else:
            content = {
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "param": "messages",
                    "code": "context_length_exceeded",
                }
            }
        return JSONResponse(status_code=400, content=content)

    from yunshu_engine.memory_admission import MemoryBusyError

    @app.exception_handler(MemoryBusyError)
    async def memory_busy_handler(request: Request, exc: MemoryBusyError):
        """A non-LLM request waited out the memory hold: retryable, so 503 with Retry-After (the queue-full shape)."""
        headers = {"Retry-After": str(exc.retry_after_s)}
        if request.url.path in ANTHROPIC_PATHS:
            content = {
                "type": "error",
                "error": {"type": "overloaded_error", "message": str(exc)},
            }
        else:
            content = {
                "error": {
                    "message": str(exc),
                    "type": "server_error",
                    "param": None,
                    "code": "memory_busy",
                    "x_yunshu": {
                        "reason": "memory_busy",
                        "retry_after_s": exc.retry_after_s,
                    },
                }
            }
        return JSONResponse(status_code=503, content=content, headers=headers)

    from yunshu_engine.exceptions import ServingPausedError

    @app.exception_handler(ServingPausedError)
    async def serving_paused_handler(request: Request, exc: ServingPausedError):
        """A route that reached a model while serving is paused (the guard covers the inference paths)."""
        from .guards import paused_response

        return paused_response(request.url.path, exc.reason, exc.retry_after_s)

    from yunshu_engine.context_budget import EmptyPromptError

    @app.exception_handler(EmptyPromptError)
    async def empty_prompt_handler(request: Request, exc: EmptyPromptError):
        """The request renders to zero prompt tokens: a client error, not a server fault."""
        message = str(exc)
        if request.url.path in ANTHROPIC_PATHS:
            content = {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": message},
            }
        else:
            content = {
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": "messages",
                    "code": "empty_prompt",
                }
            }
        return JSONResponse(status_code=400, content=content)

    from yunshu_engine.context_budget import TemplateRefusalError

    @app.exception_handler(TemplateRefusalError)
    async def template_refusal_handler(request: Request, exc: TemplateRefusalError):
        """The chat template rejects the messages: a client error, with the template's words."""
        if request.url.path in ANTHROPIC_PATHS:
            content = {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": str(exc)},
            }
        else:
            content = {
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "param": "messages",
                    "code": "template_refusal",
                }
            }
        return JSONResponse(status_code=400, content=content)

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Catch-all for unhandled exceptions — prevents stack trace leakage.

        Logs full traceback server-side, returns generic 500 to client.
        Handles MemoryError, RuntimeError, and any other unexpected exception.
        """
        import traceback

        from yunshu_engine.apc.disk_budget import is_enospc
        from yunshu_engine.exceptions import is_resource_count_failure

        if is_resource_count_failure(exc):
            # the Metal live-buffer maximum is a count of buffers, not bytes: freeing memory does not
            # clear it and the ledger's byte reclaim never fires on it, so the cache gives its idle
            # checkpoints back here and the next request starts from a cache that let them go
            gave = await _give_idle_cache_back(request)
            if gave is not None:
                logger.error(
                    "Metal live-buffer limit on %s %s: %s (gave %d idle checkpoint(s) back over %d cache(s), %d -> %d buffers)",
                    request.method,
                    request.url.path,
                    exc,
                    gave.get("dropped", 0),
                    gave.get("engines", 0),
                    gave.get("buffers_before", 0),
                    gave.get("buffers_after", 0),
                )
            else:
                logger.error(
                    "Metal live-buffer limit on %s %s: %s",
                    request.method,
                    request.url.path,
                    exc,
                )
            msg = (
                "The GPU live-buffer limit was reached; restart the server to clear it"
            )
            body = {
                "message": msg,
                "type": "server_error",
                "param": None,
                "code": "gpu_resource_limit",
            }
            if request.url.path in ANTHROPIC_PATHS:
                return JSONResponse(
                    status_code=507,
                    content={
                        "type": "error",
                        "error": {"type": "api_error", "message": msg},
                    },
                )
            return JSONResponse(
                status_code=507,
                content={
                    "error": add_hint(
                        body, 507, getattr(request.state, "request_id", None)
                    )
                },
            )
        if is_enospc(exc):
            # a store ran out of disk: tell the client what to do, keep the details in the log
            logger.error(
                "Disk full on %s %s: %s", request.method, request.url.path, exc
            )
            msg = "The server's disk is full; free space and retry"
            if request.url.path in ANTHROPIC_PATHS:
                return JSONResponse(
                    status_code=507,
                    content={
                        "type": "error",
                        "error": {"type": "api_error", "message": msg},
                    },
                )
            return JSONResponse(
                status_code=507,
                content={
                    "error": add_hint(
                        {
                            "message": msg,
                            "type": "server_error",
                            "param": None,
                            "code": "insufficient_storage",
                        },
                        507,
                        getattr(request.state, "request_id", None),
                    )
                },
            )
        if _metal_compiler_in_chain(exc):
            # the Metal shader compiler daemon died mid-request: shader compilation cannot
            # recover in-process, so name the restart instead of a generic 500 (omlx 323442a7)
            logger.error(
                "MTLCompilerService is down on %s %s: %s\n%s",
                request.method,
                request.url.path,
                exc,
                traceback.format_exc(),
            )
            msg = (
                "The Metal shader compiler service (MTLCompilerService) stopped responding; "
                "restart Yunshu — and the Mac too if this happens again"
            )
            if request.url.path in ANTHROPIC_PATHS:
                return JSONResponse(
                    status_code=503,
                    content={
                        "type": "error",
                        "error": {"type": "api_error", "message": msg},
                    },
                )
            return JSONResponse(
                status_code=503,
                content={
                    "error": add_hint(
                        {
                            "message": msg,
                            "type": "server_error",
                            "param": None,
                            "code": "metal_compiler_down",
                        },
                        503,
                        getattr(request.state, "request_id", None),
                    )
                },
            )
        logger.error(
            "Unhandled exception on %s %s: %s\n%s",
            request.method,
            request.url.path,
            exc,
            traceback.format_exc(),
        )
        path = request.url.path
        # Anthropic endpoints: return Anthropic error format
        if path in ANTHROPIC_PATHS:
            return JSONResponse(
                status_code=500,
                content={
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": "Internal server error",
                    },
                },
            )
        return JSONResponse(
            status_code=500,
            content={
                "error": add_hint(
                    {
                        "message": "Internal server error",
                        "type": "server_error",
                        "param": None,
                        "code": "internal_error",
                    },
                    500,
                    getattr(request.state, "request_id", None),
                )
            },
        )
