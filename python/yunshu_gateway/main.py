"""Yunshu L1 API Gateway — FastAPI app factory."""

import logging

from fastapi import FastAPI

from yunshu_engine import settings
from yunshu_engine.version import yunshu_version

from .error_handlers import install_error_handlers
from .guards import GatewayGuardsMiddleware
from .health import router as health_router
from .lifespan import lifespan
from .registry import EngineRegistry

logger = logging.getLogger(__name__)

_YUNSHU_LOGGERS = (
    "yunshu",
    "yunshu_gateway",
    "yunshu_engine",
    "yunshu_cli",
)


def _configure_logging() -> None:
    """Give Yunshu's own loggers an output.

    uvicorn only configures its own loggers, so without a root handler every
    yunshu_* INFO/WARNING line (engine choice, runner/kernel state, fallbacks)
    was silently dropped. An existing root configuration (an embedding app,
    pytest) is left untouched; third-party libraries stay at WARNING.
    """
    from . import log_redact

    log_redact.install()  # a URL's ?key= never reaches a log line
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    level = settings.get("YUNSHU_LOG_LEVEL")

    for name in _YUNSHU_LOGGERS:
        logging.getLogger(name).setLevel(level)


def create_app() -> FastAPI:
    _configure_logging()
    from yunshu_engine import gil_switch

    gil_switch.apply()
    app = FastAPI(
        title="Yunshu",
        version=yunshu_version(),
        description="Local LLM / VLM inference engine for Apple Silicon",
        lifespan=lifespan,
    )

    app.state.registry = EngineRegistry()
    install_error_handlers(app)

    # CORS: YUNSHU_CORS_ORIGINS (comma-separated), re-read live; a wildcard
    # never carries credentials (see middleware/live_cors.py).
    if settings.get("YUNSHU_CORS_ORIGINS").strip() == "*":
        logger.warning(
            "CORS: allow_origins=['*'] — set YUNSHU_CORS_ORIGINS for production"
        )

    from .middleware.surrogate_guard import SurrogateGuardMiddleware
    from .middleware.tool_reasoning import ToolReasoningMiddleware

    app.add_middleware(SurrogateGuardMiddleware)
    app.add_middleware(ToolReasoningMiddleware)
    # Gateway middleware (order: outermost first)
    from .middleware.auth import AuthMiddleware
    from .middleware.metrics import MetricsMiddleware
    from .middleware.rate_limit import RateLimitMiddleware
    from .middleware.request_logging import RequestLoggingMiddleware

    # MetricsMiddleware is registered LAST (below, after AuthMiddleware) so it is the
    # OUTERMOST middleware. add_middleware prepends, so the last-added wraps everything —
    # registering it here (first) made it the INNERMOST, so it only saw requests that passed
    # auth/rate-limit/body-size and EVERY gateway-level rejection (401/429/413/503) was
    # invisible to yunshu_http_requests_total / error_count / the duration histogram / the
    # aggregator's error-rate. Its own comments + the cardinality cap already assume it
    # runs before auth on attacker-controlled paths; this makes the registration match. Its
    # recording reads only path/method/status/latency (no pre-call auth state), so it is safe
    # outermost, and /metrics serving has its own _check_metrics_auth.

    # Response cache middleware: caches non-streaming responses when enabled
    if settings.get_bool("YUNSHU_RESPONSE_CACHE"):
        from .middleware.response_cache import ResponseCacheMiddleware

        app.add_middleware(ResponseCacheMiddleware)
        logger.info("ResponseCache middleware registered (YUNSHU_RESPONSE_CACHE=1)")

    app.add_middleware(
        GatewayGuardsMiddleware,
        max_request_size=settings.get("YUNSHU_MAX_REQUEST_SIZE"),
    )

    app.add_middleware(RequestLoggingMiddleware)
    if settings.get("YUNSHU_RATE_LIMIT_RPM") > 0:
        app.add_middleware(RateLimitMiddleware)
    from .request_class import RequestClassMiddleware

    # inside auth: the key can make a request background
    app.add_middleware(RequestClassMiddleware)
    app.add_middleware(AuthMiddleware)
    # Request ids, queue headers, prefill progress, per-response x_yunshu stats (outside
    # auth, so even a 401 carries X-Request-Id).
    from .x_yunshu import YunshuExtensionsMiddleware

    app.add_middleware(YunshuExtensionsMiddleware)
    from .resident_activity import ResidentActivityMiddleware

    app.add_middleware(ResidentActivityMiddleware)
    # Every request/WS holds a lease on each model it acquires until it ends, so
    # unload / TTL / eviction cannot pull it mid-response (wraps everything but the
    # metrics + disconnect layers, which hold no engine).
    from .middleware.model_lease import ModelLeaseMiddleware

    app.add_middleware(ModelLeaseMiddleware)
    from .middleware.live_cors import LiveCORSMiddleware

    # Follows YUNSHU_CORS_ORIGINS live (PATCH /v1/yunshu/cors). Added after auth / rate limit
    # so it wraps them: their 401 / 429 / 413 responses must carry CORS headers too, else a
    # browser client sees an opaque network error instead of the status.
    app.add_middleware(LiveCORSMiddleware)
    # OUTERMOST — added last so it wraps auth/rate-limit and records their
    # rejections (401/429/413/503) into the metrics, which it could not see when innermost.
    app.add_middleware(MetricsMiddleware)
    # Outermost: sees the client's disconnect (BaseHTTPMiddleware hides it).
    from .middleware.disconnect import DisconnectWatchMiddleware

    app.add_middleware(DisconnectWatchMiddleware)
    # Before anything else runs: a rebinding or cross-site request never reaches a route.
    from .middleware.host_guard import HostGuardMiddleware

    app.add_middleware(HostGuardMiddleware)
    # outside all of them: they see the /v1 path the request is served on
    from .routers.lmstudio import LMStudioPaths

    app.add_middleware(LMStudioPaths)

    # Auth: AuthMiddleware validates the static bearer token (YUNSHU_AUTH_TOKEN)
    # or a managed API key; the caller is the owner or ``key:<id>`` (see
    # middleware/auth.py). There is no tenant or RBAC layer.

    # Response cache: opt-in via YUNSHU_RESPONSE_CACHE=1
    if settings.get_bool("YUNSHU_RESPONSE_CACHE"):
        from .response_cache import get_response_cache

        app.state.response_cache = get_response_cache()
        logger.info("ResponseCache enabled (YUNSHU_RESPONSE_CACHE=1)")

    # Startup warnings
    if settings.get_bool("YUNSHU_AUTH_DISABLED"):
        logger.warning(
            "SECURITY: AUTH IS DISABLED — all endpoints are publicly accessible "
            "without any authentication. "
            "This is INSECURE and should ONLY be used in development. "
            "Set YUNSHU_AUTH_TOKEN=<secret> or remove YUNSHU_AUTH_DISABLED for production."
        )
    elif not settings.get("YUNSHU_AUTH_TOKEN"):
        logger.warning(
            "SECURITY: No YUNSHU_AUTH_TOKEN set — admin endpoints ("
            "model load/unload, settings, keys) are open to callers on this machine only (the "
            "console) and DENIED to every other address. "
            "Inference endpoints (chat/completions) remain accessible without auth. "
            "Set YUNSHU_AUTH_TOKEN=<secret> to enable full Bearer token auth."
        )

    # Import routers lazily to reduce startup memory
    from .routers import (
        anthropic,
        audio,
        chat,
        completions,
        embeddings,
        images,
        mcp,
        models,
        realtime,
        scoring,
        stream_ws,
        tokenize,
        videos,
    )
    from .routers import monitoring as gw_monitoring

    # MCP client manager (LLM → external MCP tool servers)
    # Actual initialization happens in lifespan() since init_mcp_client is async.
    # Here we just check if the singleton was already initialized (e.g. in tests).
    if settings.is_set("YUNSHU_MCP_SERVERS"):
        try:
            from yunshu_engine.mcp_client import get_mcp_client_manager

            mcp_mgr = get_mcp_client_manager()
            if mcp_mgr:
                app.state.mcp_client = mcp_mgr
                logger.info("MCP client manager already initialized")
        except Exception:
            logger.debug("MCP client setup deferred to lifespan", exc_info=True)

    # Routes — L1 Gateway
    from .routers import cancel as cancel_mod
    from .routers import ocr as ocr_mod
    from .routers import responses as responses_mod

    app.include_router(chat.router, prefix="/v1")
    from .routers import chat_stored as chat_stored_mod

    app.include_router(chat_stored_mod.router, prefix="/v1")
    from .routers import realtime_secrets as realtime_secrets_mod

    app.include_router(realtime_secrets_mod.router, prefix="/v1")
    from .routers import voices

    app.include_router(voices.router, prefix="/v1")
    from .routers import voice_preview

    app.include_router(voice_preview.router, prefix="/v1")
    from .routers import omni as omni_mod

    app.include_router(completions.router, prefix="/v1")
    from .routers import conversations as conversations_mod
    from .routers import responses_compact as responses_compact_mod

    app.include_router(
        responses_compact_mod.router, prefix="/v1"
    )  # before /responses/{id}
    app.include_router(responses_mod.router, prefix="/v1")
    app.include_router(conversations_mod.router, prefix="/v1")
    from .routers import evals as evals_mod

    app.include_router(evals_mod.router, prefix="/v1")
    app.include_router(embeddings.router, prefix="/v1")
    app.include_router(models.router, prefix="/v1")
    app.include_router(models.litellm_router)
    from .routers import batches as batches_mod
    from .routers import files as files_mod

    app.include_router(files_mod.router, prefix="/v1")  # OpenAI + Anthropic Files
    from .routers import containers as containers_mod

    app.include_router(containers_mod.router, prefix="/v1")  # OpenAI containers
    app.include_router(batches_mod.router, prefix="/v1")  # Batches + Message Batches
    app.include_router(anthropic.router, prefix="/v1")
    app.include_router(audio.router, prefix="/v1")
    app.include_router(images.router, prefix="/v1")
    app.include_router(videos.router, prefix="/v1")  # OpenAI Videos API (MiniMax-H3)
    app.include_router(tokenize.router, prefix="/v1")
    app.include_router(tokenize.router)  # vLLM-native /tokenize, /detokenize
    app.include_router(mcp.router, prefix="/v1")
    app.include_router(scoring.router, prefix="/v1")
    app.include_router(scoring.pooling_router)  # vLLM-native token pooling
    from .routers import decisions as decisions_mod
    from .routers import tavily as tavily_mod

    app.include_router(decisions_mod.router, prefix="/v1")
    app.include_router(tavily_mod.router)
    app.include_router(cancel_mod.router, prefix="/v1")
    from .routers import yunshu as yunshu_mod

    app.include_router(yunshu_mod.router, prefix="/v1")  # status, requests, warmup
    from .routers import events as events_mod

    app.include_router(events_mod.router, prefix="/v1")  # console change feed (SSE)
    from .routers import admin_routes as admin_routes_mod

    admin_routes_mod.register(app)  # downloads, local models, fit, cache, logs, bundle
    from .routers import admin_keys as admin_keys_mod

    app.include_router(admin_keys_mod.router, prefix="/v1")  # API keys + usage
    from .routers import admin_settings as admin_settings_mod

    app.include_router(
        admin_settings_mod.router, prefix="/v1"
    )  # config PATCH, service, CORS
    from .routers import admin_search as admin_search_mod

    app.include_router(admin_search_mod.router, prefix="/v1")  # search providers page
    from .routers import admin_mcp as admin_mcp_mod

    app.include_router(admin_mcp_mod.router, prefix="/v1")
    app.include_router(ocr_mod.router)
    app.include_router(realtime.router)
    from .realtime import webrtc

    app.include_router(webrtc.router)
    app.include_router(stream_ws.router)
    from .routers import ollama as ollama_mod

    app.include_router(ollama_mod.router)  # Ollama-compatible /api/*
    from .routers import lmstudio as lmstudio_mod

    app.include_router(lmstudio_mod.router)  # LM Studio native /api/v0, /api/v1
    from .routers import gemini as gemini_mod

    app.include_router(gemini_mod.router)  # Gemini API /v1beta
    app.include_router(omni_mod.router)

    # Routes — L1 Gateway Monitoring (system, models, requests, prometheus)
    app.include_router(gw_monitoring.metrics_router)
    if settings.get_bool("YUNSHU_DEBUG_ROUTES"):
        app.include_router(gw_monitoring.router)

    app.include_router(health_router)

    # Anthropic SDK sends requests to /v1/messages without /v1 prefix
    app.include_router(anthropic.router)

    # Optional built frontend. Static assets are same-origin and public; all API
    # routes retain their existing authentication rules. Hash routing needs no
    # history fallback, so missing asset paths remain 404s.
    from .console_ui import mount_console_ui

    mount_console_ui(app)

    return app


app = create_app()
