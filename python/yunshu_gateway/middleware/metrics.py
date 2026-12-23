from __future__ import annotations

"""Yunshu Gateway — Prometheus-compatible metrics middleware.

Tracks request counts, latencies, token throughput, and error rates.
Exposes /metrics endpoint for Prometheus scraping.

Metrics:
  - yunshu_http_requests_total{method,endpoint,status}
  - yunshu_request_latency_seconds{endpoint}
  - yunshu_tokens_total{type}  (prompt/completion)
  - yunshu_inferences_total
"""


import logging
import time
from threading import Lock
from typing import TYPE_CHECKING

from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import Response

from yunshu_engine import settings

from ..net.loopback import is_loopback_peer

if TYPE_CHECKING:
    from ..registry import EngineRegistry
    from .prometheus_exporter import PrometheusMetrics

logger = logging.getLogger(__name__)

# Known API prefixes — anything beyond the first two segments is collapsed
# to prevent unbounded label cardinality (unique request IDs, model names, etc.)
_MAX_LABEL_SEGMENTS = 3
# hard cap on the number of DISTINCT endpoint labels the in-memory metrics
# store will track (the middleware runs before auth, so the path is attacker-controlled).
_MAX_DISTINCT_ENDPOINTS = 256


def _normalize_endpoint(path: str) -> str:
    """Collapse path beyond the first few segments to bound label cardinality.

    E.g. /v1/chat/completions/req-abc123 -> /v1/chat/completions/{id}
        /health -> /health
        /v1/models -> /v1/models
    """
    parts = path.strip("/").split("/")
    if len(parts) <= _MAX_LABEL_SEGMENTS:
        return path
    return "/" + "/".join(parts[:_MAX_LABEL_SEGMENTS]) + "/{id}"


class _Metrics:
    """The gateway's cumulative request / token / inference / error counters.

    One store: the values live in a ``PrometheusMetrics`` (the process-wide one, or a private one for tests), so
    ``/metrics`` renders them once with the rest of the exporter. This class owns what the exporter cannot: the
    bound on distinct endpoint labels and the one place a finished request is recorded."""

    def __init__(
        self, store: PrometheusMetrics | None = None, *, shared: bool = False
    ) -> None:
        """``shared``: the process-wide exporter (resolved at each use, so a test reset of it is followed).
        Otherwise a private store (``store``, or a fresh one): a test's counters stay its own."""
        from .prometheus_exporter import PrometheusMetrics

        self._store = None if shared else (store or PrometheusMetrics())
        self._lock = Lock()

    @property
    def pm(self) -> PrometheusMetrics:
        from .prometheus_exporter import get_prometheus_metrics

        return self._store if self._store is not None else get_prometheus_metrics()

    # Read views (tests, console): the totals the counters hold.
    @property
    def prompt_tokens(self) -> int:
        return self.pm._counters["tokens_total"].get({"type": "prompt"})

    @property
    def completion_tokens(self) -> int:
        return self.pm._counters["tokens_total"].get({"type": "completion"})

    @property
    def inference_count(self) -> int:
        return self.pm._counters["inferences_total"].get()

    @property
    def error_count(self) -> int:
        return self.pm._counters["errors_total"].get()

    @property
    def latency_total_count(self) -> dict[str, int]:
        summary = self.pm.summary("request_latency_seconds")
        return {label: summary.count(label) for label in summary.labels()}

    def record_request(
        self, endpoint: str, method: str, status: int, latency: float
    ) -> str:
        pm = self.pm
        summary = pm.summary("request_latency_seconds")
        with self._lock:
            # Bound distinct-endpoint cardinality. MetricsMiddleware is the OUTERMOST middleware (it runs before
            # auth rejects a request) and _normalize_endpoint passes short unknown paths (<= 3 segments) through
            # raw, so an unauthenticated client looping GET /a, /b, /c ... would grow the per-endpoint series
            # without limit. Once _MAX_DISTINCT_ENDPOINTS exist, any NEW endpoint is bucketed under one label.
            if (
                not summary.has(endpoint)
                and summary.label_count() >= _MAX_DISTINCT_ENDPOINTS
            ):
                endpoint = "/{other}"
            summary.observe(endpoint, latency)
        pm.inc_counter(
            "http_requests_total",
            {"method": method, "endpoint": endpoint, "status": str(status)},
        )
        if status >= 400:
            pm.inc_counter("errors_total")
        # The exporter's own request series use the same bounded endpoint label, so an endpoint flood cannot
        # churn their label-series cap and reset counters (spurious rate() resets).
        pm.inc_counter(
            "request_total",
            {"method": method, "status": str(status), "endpoint": endpoint},
        )
        pm.observe_histogram(
            "request_duration_seconds", latency, {"endpoint": endpoint}
        )
        return endpoint

    def record_tokens(self, prompt: int, completion: int) -> None:
        pm = self.pm
        pm.inc_counter("tokens_total", {"type": "prompt"}, prompt)
        pm.inc_counter("tokens_total", {"type": "completion"}, completion)
        # The rolling-window aggregator's request points carry no token counts (they are recorded at
        # HTTP-middleware scope, before generation), so its token throughput comes from here.
        try:
            from .metrics_aggregator import get_metrics_aggregator

            get_metrics_aggregator().record_tokens(prompt, completion)
        except Exception:
            logger.debug("metrics aggregator recording failed", exc_info=True)
        if completion:
            pm.inc_counter("tokens_generated_total", None, completion)

    def record_inference(self) -> None:
        self.pm.inc_counter("inferences_total")

    def extra_lines(self, registry: EngineRegistry | None = None) -> list[str]:
        """The gauges that are read from the machine and the engines at scrape time (GPU memory, footprint,
        engine / model counts), not stored."""
        lines: list[str] = []
        # GPU memory gauges
        try:
            import mlx.core as mx

            active = mx.get_active_memory()
            peak = mx.get_peak_memory()
            cache = mx.get_cache_memory()
            lines.append("")
            lines.append("# HELP yunshu_gpu_memory_bytes GPU memory usage")
            lines.append("# TYPE yunshu_gpu_memory_bytes gauge")
            lines.append(f'yunshu_gpu_memory_bytes{{type="active"}} {active}')
            lines.append(f'yunshu_gpu_memory_bytes{{type="peak"}} {peak}')
            lines.append(f'yunshu_gpu_memory_bytes{{type="cache"}} {cache}')
        except Exception:
            logger.debug("GPU memory stats unavailable", exc_info=True)

        try:
            from yunshu_engine import footprint_sampler

            lines.extend(footprint_sampler.metric_lines())
        except Exception:
            logger.debug("footprint sampler metrics unavailable", exc_info=True)

        # Engine stats (if available)
        try:
            manager = registry.model_manager if registry is not None else None
            total_active = 0
            total_waiting = 0
            total_running = 0
            total_registered = 0
            if manager is not None:
                for entry in manager.list_entries():
                    total_registered += 1
                    # Re-check is_loaded under a snapshot — the engine may be
                    # unloaded concurrently between the outer check and get_stats().
                    if entry.is_loaded and entry.engine is not None:
                        total_running += 1
                        if hasattr(entry.engine, "get_stats"):
                            try:
                                s = entry.engine.get_stats()
                            except Exception:
                                logger.debug(
                                    "engine.get_stats() failed for %s (concurrent unload?)",
                                    getattr(entry, "model_id", "?"),
                                    exc_info=True,
                                )
                                continue
                            total_active += s.get(
                                "active_collectors",
                                s.get("scheduler_running", s.get("active", 0)),
                            )
                            total_waiting += s.get(
                                "scheduler_waiting", s.get("waiting", 0)
                            )
            elif registry is not None:
                engine = registry.get_engine()
                if (
                    engine
                    and hasattr(engine, "is_loaded")
                    and engine.is_loaded
                    and hasattr(engine, "get_stats")
                ):
                    s = engine.get_stats()
                    total_active = s.get(
                        "active_collectors",
                        s.get("scheduler_running", s.get("active", 0)),
                    )
                    total_waiting = s.get("scheduler_waiting", s.get("waiting", 0))
                    if s.get("loaded"):
                        total_running = 1

            lines.append("")
            lines.append("# HELP yunshu_engine_requests Engine request gauges")
            lines.append("# TYPE yunshu_engine_requests gauge")
            lines.append(f'yunshu_engine_requests{{state="active"}} {total_active}')
            lines.append(f'yunshu_engine_requests{{state="waiting"}} {total_waiting}')
            lines.append(f'yunshu_engine_models{{state="running"}} {total_running}')
            lines.append(
                f'yunshu_engine_models{{state="registered"}} {total_registered}'
            )
        except Exception:
            logger.debug("engine stats unavailable", exc_info=True)

        return lines

    def to_prometheus(self, registry: EngineRegistry | None = None) -> str:
        """Prometheus text: the store's series and the scrape-time gauges."""
        return self.pm.generate() + "\n".join(self.extra_lines(registry)) + "\n"


# Module-level metrics singleton
_metrics = _Metrics(shared=True)


def get_metrics() -> _Metrics:
    return _metrics


def _check_metrics_auth(request: Request) -> None:
    """Validate auth on the /metrics endpoint.

    SECURITY : MetricsMiddleware is the OUTERMOST middleware and
    short-circuits /metrics by returning a Response WITHOUT calling call_next,
    so AuthMiddleware (innermost) never runs for this path. Therefore
    validate the static bearer token independently here.

    Single-owner model: the static ``YUNSHU_AUTH_TOKEN`` and stored API keys with the
    ``admin`` scope are honored (stored keys switch auth on, like a token, everywhere else);
    there are no roles beyond the ``admin`` scope. With no token and no stored key the
    endpoint stays open for Prometheus scrapers.

    Raises ``HTTPException``; ``MetricsMiddleware`` turns it into the JSON error envelope
    (it runs outside the exception handlers, so letting it escape would be a 500).
    """
    from yunshu_common.token_compare import tokens_equal

    if settings.get_bool("YUNSHU_AUTH_DISABLED"):
        return

    static_token = settings.get("YUNSHU_AUTH_TOKEN") or ""

    # Honor an upstream-authenticated request if one exists (defensive — for
    # paths/orderings where AuthMiddleware did run first). The simplified
    # middleware stamps request.state.role="owner" on every authenticated request.
    if hasattr(request, "state"):
        _role = str(getattr(request.state, "role", "") or "").lower()
        if _role in ("admin", "system", "owner"):
            return

    from yunshu_gateway.security import key_store
    from yunshu_gateway.security.principal import AuthFailureError

    store = key_store.get_store()
    # No auth configured at all → allow for Prometheus scraper compatibility.
    if not static_token and not store.has_keys():
        return

    # Auth IS configured but the per-request state was never set (see docstring) —
    # validate the credential ourselves.
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
    else:
        token = request.headers.get("x-api-key", "") or request.headers.get(
            "x-goog-api-key", ""
        )
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )

    from . import auth_lockout as lockout

    # Static token (constant-time compare).
    if static_token and tokens_equal(token, static_token):
        lockout.succeeded(request)
        return

    # A stored key reads the metrics only with the admin scope (no quota is charged).
    try:
        principal = store.authenticate(token)
    except AuthFailureError:
        pass
    else:
        lockout.succeeded(request)
        if "admin" in principal.scopes:
            return
        raise HTTPException(
            status_code=403, detail="Metrics need an API key with the admin scope"
        )

    # A wrong credential here counts toward the same per-client backoff as every other route.
    wait = lockout.blocked(request)
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many failed authentication attempts",
            headers={"Retry-After": str(wait)},
        )
    lockout.record_failure(request)
    raise HTTPException(
        status_code=401,
        detail="Invalid API key",
        headers={"WWW-Authenticate": "Bearer"},
    )


class MetricsMiddleware:
    """Collect request metrics for Prometheus (pure ASGI: streamed chunks pass untouched)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # Serve metrics endpoint
        if scope["path"] == "/metrics":
            try:
                response = self._metrics_page(Request(scope, receive))
            except HTTPException as exc:
                from ..error_envelope import format_error_response

                response = format_error_response(
                    scope["path"],
                    str(exc.detail),
                    exc.status_code,
                    extra_headers=dict(exc.headers or {}),
                )
            await response(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        peer = scope.get("client")
        # Only direct loopback telemetry reads may opt out; forwarded requests and
        # inference calls must remain visible even if they supply the header.
        internal = (
            scope["method"] == "GET"
            and scope["path"]
            in {
                "/health",
                "/health/live",
                "/health/ready",
                "/v1/models",
                "/v1/yunshu/status",
                "/v1/yunshu/requests/recent",
                "/v1/yunshu/host",
                "/v1/yunshu/maintenance",
                "/v1/yunshu/memory",
                "/v1/yunshu/history",
                "/v1/yunshu/spec-decode",
                "/debug/spec-decode",
                "/debug/kv-cache",
            }
            and headers.get(b"x-yunshu-internal") == b"1"
            and b"x-forwarded-for" not in headers
            and b"forwarded" not in headers
            and is_loopback_peer(peer[0] if peer else None)
        )
        if internal:
            await self.app(scope, receive, send)
            return

        t0 = time.monotonic()
        recorded = False

        async def send_recording(message):
            nonlocal recorded
            if message["type"] == "http.response.start" and not recorded:
                recorded = True
                self._record(
                    scope["method"],
                    scope["path"],
                    message["status"],
                    time.monotonic() - t0,
                )
            await send(message)

        await self.app(scope, receive, send_recording)

    def _metrics_page(self, request: Request) -> Response:
        _check_metrics_auth(request)
        parts: list[str] = []
        try:
            # The prefix cache (APC), busy state and admission gauges of the engines: this middleware serves
            # /metrics before the router does, so it fills them into the store itself.
            from ..routers.monitoring import (
                _populate_apc_metrics,
                _populate_busy_metrics,
                _populate_memory_admission_metrics,
            )

            pm = _metrics.pm
            registry = request.app.state.registry
            _populate_apc_metrics(registry, pm)
            _populate_busy_metrics(registry, pm)
            _populate_memory_admission_metrics(registry, pm)
        except Exception:
            logger.debug("operation failed", exc_info=True)
        parts.append(_metrics.to_prometheus(request.app.state.registry))
        from yunshu_engine.telemetry.sampler import get as get_telemetry

        host_telemetry = get_telemetry()
        if host_telemetry is not None:
            parts.append(host_telemetry.prometheus())
        return Response(
            content="\n".join(parts),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    def _record(self, method: str, path: str, status: int, latency: float) -> None:
        # Normalize the endpoint for label cardinality bounding: raw paths like
        # /v1/chat/completions/req-abc123 would create unbounded label series.
        # record_request returns the bucketed endpoint (/{other} past the distinct-endpoint cap) so the
        # aggregator uses the same bounded label.
        normalized_ep = _normalize_endpoint(path)
        bucketed_ep = (
            _metrics.record_request(
                endpoint=normalized_ep, method=method, status=status, latency=latency
            )
            or normalized_ep
        )
        try:
            from .metrics_aggregator import get_metrics_aggregator

            get_metrics_aggregator().record_request(
                method=method,
                path=bucketed_ep,
                status=status,
                duration_ms=latency * 1000,
            )
        except Exception:
            logger.debug("metrics aggregator recording failed", exc_info=True)
