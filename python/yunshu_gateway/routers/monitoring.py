"""Yunshu Gateway — Monitoring router.

Gateway monitoring endpoints: system stats, model status, active requests —
for real-time observability by operators and Prometheus scraping.

Security: All monitoring endpoints require authentication (deny-by-default).
Set YUNSHU_AUTH_TOKEN or YUNSHU_AUTH_DISABLED=true for access.
"""

import logging
import os
import platform
import subprocess
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from yunshu_common.token_compare import tokens_equal

if TYPE_CHECKING:
    from ..registry import EngineRegistry

logger = logging.getLogger(__name__)

from yunshu_engine import settings

from ..middleware.metrics_aggregator import get_metrics_aggregator
from ..middleware.prometheus_exporter import get_prometheus_metrics

router = APIRouter(prefix="/debug", tags=["debug"])
metrics_router = APIRouter(tags=["metrics"])


def _is_loopback_request(request: Request) -> bool:
    """True for a direct loopback client: no proxy header, and a loopback ``Host`` (a
    DNS-rebinding page connects from 127.0.0.1 too, but names its own host)."""
    from ..local_operator import came_through_proxy
    from ..net.loopback import is_loopback_host, is_loopback_peer

    if settings.get("YUNSHU_BEHIND_PROXY") or came_through_proxy(request.headers):
        return False
    if any(h in request.headers for h in ("x-forwarded-for", "forwarded", "x-real-ip")):
        return False
    host = request.headers.get("host")
    if host and not is_loopback_host(host):
        return False
    return is_loopback_peer(request.client.host if request.client else "")


def _keyed_console_request(request: Request, auth_token: str | None) -> bool:
    """The console on this Mac, on an engine with stored keys: no credential, as for its other pages."""
    from ..local_operator import local_console_route
    from ..security import key_store

    return (
        key_store.get_store().has_keys()
        and not request.headers.get("authorization")
        and not request.headers.get("x-api-key")
        and local_console_route(request, auth_token or "")
    )


def _check_permission(request: Request) -> None:
    """Check auth on monitoring endpoints (deny-by-default).

    Validates Bearer token against YUNSHU_AUTH_TOKEN using constant-time
    comparison to prevent timing attacks.  Follows the same pattern as
    cancel.py._check_auth.
    """
    # Skip redundant re-check when called from /all aggregator
    if getattr(request.state, "_monitoring_authed", False):
        return
    if settings.get_bool("YUNSHU_AUTH_DISABLED"):
        return
    principal = getattr(request.state, "principal", None)
    if principal is not None and "admin" in principal.scopes:
        return  # the auth layer admitted an admin-scope key (or the static token)
    auth_token = settings.get("YUNSHU_AUTH_TOKEN")
    if principal is None and _keyed_console_request(request, auth_token):
        return
    if (
        not auth_token
        and settings.get_bool("YUNSHU_OBSERVE")
        and _is_loopback_request(request)
    ):
        # Observe mode without a token: this Mac only.
        return
    if not auth_token:
        # No auth configured — deny access.
        raise HTTPException(
            status_code=401,
            detail="Monitoring requires authentication. Set YUNSHU_AUTH_TOKEN or YUNSHU_AUTH_DISABLED=true.",
        )
    # Validate the request actually presents the correct token.
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid Authorization header",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = auth_header[7:]
    if not tokens_equal(token, auth_token):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _collect_engines(registry: "EngineRegistry") -> list[tuple[str, Any]]:
    """Collect all loaded engines from the model manager, falling back to the single engine."""
    engines = []
    if registry.model_manager is not None:
        for entry in registry.model_manager.list_entries():
            if (
                entry.is_loaded
                and hasattr(entry, "engine")
                and entry.engine is not None
            ):
                engines.append((entry.model_id, entry.engine))
    if not engines and registry.engine is not None:
        engines.append(("default", registry.engine))
    return engines


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sysctl(name: str) -> int | None:
    """Read a macOS sysctl integer value, or None on failure."""
    try:
        r = subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, timeout=2
        )
        return int(r.stdout.strip())
    except Exception:
        logger.debug(f"sysctl {name} read failed", exc_info=True)
        return None


def _get_cpu_info() -> dict[str, Any]:
    """Return CPU usage percent and core count."""
    try:
        import psutil

        cpu_pct = psutil.cpu_percent(interval=0.1)
        cores = psutil.cpu_count(logical=True)
        phys_cores = psutil.cpu_count(logical=False)
    except ImportError:
        cpu_pct = 0.0
        phys_cores = _sysctl("hw.physicalcpu") or 0
        cores = _sysctl("hw.logicalcpu") or phys_cores
    return {"percent": cpu_pct, "physical_cores": phys_cores, "logical_cores": cores}


def _get_memory_info() -> dict[str, Any]:
    """Return RAM usage stats."""
    try:
        import psutil

        mem = psutil.virtual_memory()
        return {
            "total_bytes": mem.total,
            "used_bytes": mem.used,
            "available_bytes": mem.available,
            "percent": mem.percent,
        }
    except ImportError:
        total = _sysctl("hw.memsize") or 0
        return {
            "total_bytes": total,
            "used_bytes": 0,
            "available_bytes": 0,
            "percent": 0.0,
            "note": "psutil not available — install for detailed memory stats",
        }


def _get_gpu_info() -> dict[str, Any]:
    """Return Apple GPU / UMA memory info via MLX."""
    try:
        import mlx.core as mx

        active = mx.get_active_memory()
        peak = mx.get_peak_memory()
        cache = mx.get_cache_memory()
        total = _sysctl("hw.memsize") or 0
        util = (active / total * 100) if total > 0 else 0.0
        mlx_version = getattr(mx, "__version__", "unknown")
        return {
            "active_bytes": active,
            "peak_bytes": peak,
            "cache_bytes": cache,
            "total_uma_bytes": total,
            "utilization_pct": round(util, 1),
            "mlx_version": mlx_version,
        }
    except Exception as e:
        logger.debug(f"gpu info collection failed: {e}", exc_info=True)
        return {"error": str(e)}


def _get_model_status(registry: "EngineRegistry") -> list[dict[str, Any]]:
    """Return status list of loaded/registered models."""

    results: list[dict[str, Any]] = []

    manager = registry.model_manager
    if manager is not None:
        for mid, entry in ((e.model_id, e) for e in manager.list_entries()):
            info: dict[str, Any] = {
                "model_id": mid,
                "loaded": entry.is_loaded,
                "pinned": entry.is_pinned,
                "size_bytes": entry.estimated_bytes,
            }
            if entry.is_loaded and entry.engine and hasattr(entry.engine, "get_stats"):
                try:
                    info["stats"] = entry.engine.get_stats()
                except Exception:
                    logger.debug(
                        f"failed to get stats for {entry.model_id}", exc_info=True
                    )
            results.append(info)
        return results

    engine = registry.get_engine()
    if engine and hasattr(engine, "is_loaded") and engine.is_loaded:
        results.append(
            {
                "model_id": getattr(engine, "model_name", "default"),
                "loaded": True,
                "stats": engine.get_stats() if hasattr(engine, "get_stats") else {},
            }
        )
    return results


def _in_flight_raw() -> list[dict[str, Any]]:
    """Each in-flight request as the engine's own counters say it (the console's debug view
    compares these with what it displays). Times are ms after arrival; None = not reached."""
    import time

    from ..x_yunshu import registry

    out: list[dict[str, Any]] = []
    now = time.perf_counter()
    for info in registry.active():
        st = info.stats
        row: dict[str, Any] = {
            "request_id": info.request_id,
            "path": info.path,
            "stream": info.stream,
            "elapsed_ms": round((now - info.arrived) * 1000.0, 1),
            "has_stats": st is not None,
        }
        if st is not None:

            def off(t: float | None) -> float | None:
                return round((t - info.arrived) * 1000.0, 1) if t else None

            row.update(
                phase=st.phase,
                prompt_tokens=st.prompt_tokens,
                cached_tokens=st.cached_tokens,
                prefill_done=st.prefill_done,
                prefill_total=st.prefill_total,
                prefill_known=getattr(st, "prefill_known", True),
                generated=st.generated,
                t_admit_ms=off(st.t_admit),
                t_prefill_start_ms=off(getattr(st, "t_prefill_start", None)),
                t_first_ms=off(st.t_first),
                t_last_ms=off(st.t_last),
            )
        out.append(row)
    return out


def _get_active_requests(registry: "EngineRegistry") -> dict[str, Any]:
    """Return active request statistics."""

    active = 0
    waiting = 0
    processed = 0

    manager = registry.model_manager
    if manager is not None:
        for entry in manager.list_entries():
            if entry.is_loaded and entry.engine and hasattr(entry.engine, "get_stats"):
                s = entry.engine.get_stats()
                active += s.get(
                    "active_collectors", s.get("scheduler_running", s.get("active", 0))
                )
                waiting += s.get("scheduler_waiting", s.get("waiting", 0))
                processed += s.get("num_requests_processed", 0)
    else:
        engine = registry.get_engine()
        if (
            engine
            and hasattr(engine, "is_loaded")
            and engine.is_loaded
            and hasattr(engine, "get_stats")
        ):
            s = engine.get_stats()
            active = s.get(
                "active_collectors", s.get("scheduler_running", s.get("active", 0))
            )
            waiting = s.get("scheduler_waiting", s.get("waiting", 0))
            processed = s.get("num_requests_processed", 0)

    # Also include metrics aggregator data.
    agg = get_metrics_aggregator()
    summary = agg.get_summary(window_seconds=60)

    return {
        "active": active,
        "waiting": waiting,
        "total_processed": processed,
        "last_minute": summary,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/engine")
async def engine_stats(request: Request) -> dict[str, Any]:
    """Engine-level statistics — gateway view aggregating loaded engines.

    Mirrors /api/v1/monitoring/engine (L2 control plane) so the /gw/
    monitoring tree is feature-complete; some clients (WebUI, monitors)
    historically hit /api/v1/gw/monitoring/* exclusively and the
    previously-missing /engine path returned 404.
    """
    registry = request.app.state.registry
    _check_permission(request)
    engines = _collect_engines(registry)
    if not engines:
        return {"loaded": False, "model": None, "engines": []}
    per_engine = []
    total_active = 0
    total_waiting = 0
    total_processed = 0
    step_counter = 0
    for model_id, engine in engines:
        if not hasattr(engine, "get_stats"):
            continue
        try:
            s = engine.get_stats()
        except Exception:
            logger.debug("engine.get_stats failed for %s", model_id, exc_info=True)
            continue
        per_engine.append({"model_id": model_id, "stats": s})
        total_active += s.get(
            "active_collectors",
            s.get("scheduler_running") or s.get("active") or 0,
        )
        total_waiting += s.get("scheduler_waiting") or s.get("waiting") or 0
        total_processed += s.get("num_requests_processed", 0)
        step_counter = max(
            step_counter, s.get("scheduler_step_counter", s.get("step_counter", 0))
        )
    # ServerMetrics is the source of truth for total counters (the fast
    # path bypasses scheduler counters).
    total_prompt_tokens = 0
    total_completion_tokens = 0
    try:
        from yunshu_engine.server_metrics import get_server_metrics

        snap = get_server_metrics().get_snapshot(scope="session")
        total_prompt_tokens = int(snap.get("total_prompt_tokens", 0))
        total_completion_tokens = int(snap.get("total_completion_tokens", 0))
        if total_processed == 0:
            total_processed = int(snap.get("total_requests", 0))
    except Exception:
        logger.debug("ServerMetrics snapshot unavailable", exc_info=True)
    return {
        "loaded": True,
        "model": ", ".join(m for m, _ in engines),
        "engines": per_engine,
        "active_requests": total_active,
        "waiting_requests": total_waiting,
        "step_counter": step_counter,
        "requests_processed": total_processed,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
    }


@router.get("/system")
async def system_stats(request: Request) -> dict[str, Any]:
    """System-level statistics: CPU, memory, GPU, runtime info."""
    _check_permission(request)
    result = {
        "cpu": _get_cpu_info(),
        "memory": _get_memory_info(),
        "gpu": _get_gpu_info(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pid": os.getpid(),
        "hostname": platform.node(),
    }

    return result


@router.get("/models")
async def models_status(request: Request) -> dict[str, Any]:
    """Model status list (loaded, stats, etc.)."""
    registry = request.app.state.registry
    _check_permission(request)
    models = _get_model_status(registry)
    return {
        "models": models,
        "total": len(models),
    }


@router.get("/requests")
async def requests_stats(
    request: Request,
    window: int = Query(60, ge=1, le=3600, description="Aggregation window in seconds"),
) -> dict[str, Any]:
    """Active and recent request statistics."""
    registry = request.app.state.registry
    _check_permission(request)
    data = _get_active_requests(registry)
    data["in_flight"] = _in_flight_raw()
    # Add aggregator percentiles.
    agg = get_metrics_aggregator()
    data["latency_percentiles"] = agg.get_percentiles(
        "duration_ms", window_seconds=window
    )
    data["token_percentiles"] = agg.get_percentiles("tokens_out", window_seconds=window)
    data["endpoint_breakdown"] = agg.get_endpoint_breakdown(window_seconds=window)

    # ITL stats from ServerMetrics (batch-path ITL tracking)
    try:
        from yunshu_engine.server_metrics import get_server_metrics

        sm = get_server_metrics()
        data["itl"] = sm.get_itl_stats()
    except Exception:
        logger.debug("ITL stats unavailable", exc_info=True)

    return data


@router.get("/prometheus", response_class=PlainTextResponse)
async def prometheus_export(request: Request) -> str:
    """Full Prometheus exposition-format output with live engine stats."""
    registry = request.app.state.registry
    _check_permission(request)
    pm = get_prometheus_metrics()

    # Per-model gauges (labelled with model_id so several loaded models do not overwrite each other).
    from yunshu_engine.engine import Engine

    engines: list[tuple[str, Any]] = []
    manager = registry.model_manager
    if manager is not None:
        engines = [
            (entry.model_id, entry.engine)
            for entry in manager.list_entries()
            if entry.is_loaded and isinstance(getattr(entry, "engine", None), Engine)
        ]
    else:
        engine = registry.get_engine()
        if isinstance(engine, Engine):
            engines = [(getattr(engine, "model_name", "default"), engine)]
    for mid, eng in engines:
        ml = {"model_id": mid}
        try:
            from yunshu_engine.server_metrics import get_server_metrics

            itl = get_server_metrics().get_itl_stats()
            pm.set_gauge("itl_p50_ms", itl.get("itl_p50_ms", 0), labels=ml)
            pm.set_gauge("itl_p99_ms", itl.get("itl_p99_ms", 0), labels=ml)
        except Exception:
            logger.debug("ITL gauge population failed", exc_info=True)
        try:
            prefix = eng.get_kv_cache_stats().get("prefix_cache", {})
            if prefix:
                pm.set_gauge(
                    "kv_prefix_cache_entries", prefix.get("entries", 0), labels=ml
                )
                pm.set_counter("kv_prefix_cache_hits", prefix.get("hits", 0), labels=ml)
                pm.set_counter(
                    "kv_prefix_cache_misses", prefix.get("misses", 0), labels=ml
                )
                pm.set_counter(
                    "kv_prefix_cache_hash_collisions",
                    prefix.get("hash_collisions", 0),
                    labels=ml,
                )
        except Exception:
            logger.debug("KV cache gauge population failed", exc_info=True)

    _populate_apc_metrics(registry, pm)
    _populate_busy_metrics(registry, pm)
    _populate_memory_admission_metrics(registry, pm)
    from yunshu_engine.spec_metrics import snapshot as spec_snapshot

    for row in spec_snapshot()["data"]:
        labels = {"mode": row["mode"], "engine": "vlm"}
        for key in ("num_drafts", "num_draft_tokens", "num_accepted_tokens"):
            pm.set_counter("vlm_spec_" + key, row[key], labels=labels)
        for depth in row["per_depth"]:
            depth_labels = {**labels, "position": str(depth["position"])}
            pm.set_counter(
                "vlm_spec_draft_tokens_per_position",
                depth["drafted"],
                labels=depth_labels,
            )
            pm.set_counter(
                "vlm_spec_accepted_tokens_per_position",
                depth["accepted"],
                labels=depth_labels,
            )
    return pm.generate()


_APC_GAUGES = (
    ("memory_max_bytes", "apc_memory_max_bytes"),
    ("resident_bytes", "apc_resident_bytes"),
    ("entries", "apc_entries"),
    ("head_checkpoints", "apc_head_checkpoints"),
    ("disk_bytes", "apc_disk_bytes"),
    ("disk_written_today_bytes", "apc_disk_written_today_bytes"),
    ("disk_max_bytes", "apc_disk_max_bytes"),
    ("disk_pending_bytes", "apc_disk_pending_bytes"),
    ("warm_bytes", "apc_warm_bytes"),
    ("warm_max_bytes", "apc_warm_max_bytes"),
    ("warm_entries", "apc_warm_entries"),
    ("warm_ratio", "apc_warm_compression_ratio"),
)
_APC_COUNTERS = (
    ("lookups_hit", "apc_lookups_hit"),
    ("lookups_miss", "apc_lookups_miss"),
    ("matched_tokens", "apc_matched_tokens"),
    ("exact_hits", "apc_exact_hits"),
    ("exact_stores", "apc_exact_stores"),
    ("disk_hits", "apc_disk_hits"),
    ("disk_writes", "apc_disk_writes"),
    ("disk_written_bytes", "apc_disk_written_bytes"),
    ("disk_write_avoided_estimate_bytes", "apc_disk_write_avoided_estimate_bytes"),
    ("disk_persist_deferred", "apc_disk_persist_deferred"),
    ("dropped_unpersisted_lost", "apc_dropped_unpersisted_lost"),
    ("memory_evictions", "apc_memory_evictions"),
    ("memory_skips", "apc_memory_skips"),
    ("warm_demotions", "apc_warm_demotions"),
    ("warm_hits", "apc_warm_hits"),
    ("warm_evicted_to_ssd", "apc_warm_evicted_to_ssd"),
    ("warm_dropped", "apc_warm_dropped"),
    ("warm_corrupt", "apc_warm_corrupt"),
)


def _populate_busy_metrics(registry: "EngineRegistry", pm) -> None:
    """Cumulative GPU-busy seconds per engine: ``yunshu_gpu_busy_seconds_total`` (all runner
    slices) and ``yunshu_round_driver_busy_seconds_total``; idle fraction = 1 - rate() of the counter."""
    try:
        for model_id, engine in _collect_engines(registry):
            fn = getattr(engine, "busy_snapshot", None)
            snap = fn() if callable(fn) else None
            if not snap:
                continue
            ml = {"model_id": model_id}
            pm.set_counter(
                "gpu_busy_seconds", snap["slices"]["busy_seconds"], labels=ml
            )
            pm.set_counter(
                "round_driver_busy_seconds",
                snap["round_driver"]["busy_seconds"],
                labels=ml,
            )
    except Exception:
        logger.debug("busy-time metrics population failed", exc_info=True)


def _populate_memory_admission_metrics(registry: "EngineRegistry", pm) -> None:
    """Memory-admission gauges / counters of every loaded VLM-runner engine."""
    try:
        for model_id, engine in _collect_engines(registry):
            fn = getattr(engine, "memory_admission_snapshot", None)
            snap = fn() if callable(fn) else None
            if not snap:
                continue
            ml = {"model_id": model_id}
            for key, name in (
                ("held_now", "memory_admission_held"),
                ("available_bytes", "memory_admission_available_bytes"),
                ("reserve_bytes", "memory_admission_reserve_bytes"),
                ("swap_used_bytes", "memory_admission_swap_used_bytes"),
                ("pressure_level", "memory_admission_pressure_level"),
            ):
                if snap.get(key) is not None:
                    pm.set_gauge(name, snap[key], labels=ml)
            for key, name in (
                ("holds", "memory_admission_holds"),
                ("sheds", "memory_pressure_sheds"),
                ("shed_bytes", "memory_pressure_shed_bytes"),
            ):
                pm.set_counter(name, snap.get(key, 0), labels=ml)
    except Exception:
        logger.debug("memory-admission metrics population failed", exc_info=True)


def _populate_apc_metrics(registry: "EngineRegistry", pm) -> None:
    """Prefix-cache (APC) gauges / counters of every loaded VLM-runner engine."""
    try:
        for model_id, engine in _collect_engines(registry):
            snap_fn = getattr(engine, "apc_snapshot", None)
            snap = snap_fn() if callable(snap_fn) else None
            if not snap:
                continue
            ml = {"model_id": model_id}
            for key, name in _APC_GAUGES:
                if snap.get(key) is not None:
                    pm.set_gauge(name, snap[key], labels=ml)
            for key, name in _APC_COUNTERS:
                if snap.get(key) is not None:
                    pm.set_counter(name, snap[key], labels=ml)
            for t in snap.get("storage_tiers") or []:
                tl = {**ml, "tier": str(t.get("name"))}
                for key, name in (
                    ("used_bytes", "apc_storage_tier_used_bytes"),
                    ("cap_bytes", "apc_storage_tier_cap_bytes"),
                    ("entries", "apc_storage_tier_entries"),
                    ("read_bps", "apc_storage_tier_read_bytes_per_second"),
                ):
                    if t.get(key) is not None:
                        pm.set_gauge(name, t[key], labels=tl)
                pm.set_gauge(
                    "apc_storage_tier_available",
                    int(bool(t.get("available"))),
                    labels=tl,
                )
                pm.set_counter("apc_storage_tier_hits", t.get("hits", 0), labels=tl)
                if t.get("invalidated") is not None:
                    pm.set_counter(
                        "apc_storage_tier_invalidated", t["invalidated"], labels=tl
                    )
            for tier, count in (snap.get("tier_hits") or {}).items():
                pm.set_counter(
                    "apc_tier_lookups", count, labels={**ml, "tier": str(tier)}
                )
    except Exception:
        logger.debug("APC metrics population failed", exc_info=True)


@router.get("/kv-cache")
async def kv_cache_stats(request: Request) -> dict[str, Any]:
    """KV prefix cache statistics."""
    registry = request.app.state.registry
    _check_permission(request)
    from yunshu_engine.engine import Engine

    caches = []
    manager = registry.model_manager
    if manager is not None:
        for entry in manager.list_entries():
            if entry.is_loaded and isinstance(getattr(entry, "engine", None), Engine):
                try:
                    stats = entry.engine.get_kv_cache_stats()
                    caches.append({"model_id": entry.model_id, **stats})
                except Exception:
                    logger.debug(
                        f"kv cache stats unavailable for {entry.model_id}",
                        exc_info=True,
                    )
                    caches.append({"model_id": entry.model_id, "error": "unavailable"})
    else:
        engine = registry.get_engine()
        if engine and isinstance(engine, Engine):
            try:
                caches.append(
                    {"model_id": engine.model_name, **engine.get_kv_cache_stats()}
                )
            except Exception:
                logger.debug("kv cache stats unavailable", exc_info=True)
    return {"caches": caches}


@router.get("/spec-decode")
async def spec_decode_stats(request: Request) -> dict[str, Any]:
    """Speculative decoding: the draft kind each loaded engine runs and the driver's counters."""
    registry = request.app.state.registry
    _check_permission(request)
    from yunshu_engine.engine import Engine
    from yunshu_engine.spec_metrics import snapshot as spec_snapshot

    def _spec_info(model_id: str, engine: Engine) -> dict:
        kind = getattr(getattr(engine, "_batch_runner", None), "draft_kind", None)
        return {
            "model_id": model_id,
            "spec_enabled": kind is not None,
            "mtp_enabled": kind == "mtp",
            "draft_kind": kind,
        }

    results = []
    manager = registry.model_manager
    if manager is not None:
        for entry in manager.list_entries():
            if entry.is_loaded and isinstance(getattr(entry, "engine", None), Engine):
                results.append(_spec_info(entry.model_id, entry.engine))
    else:
        # Single-model mode: no manager; fall back to the lone engine.
        engine = registry.get_engine()
        if isinstance(engine, Engine):
            results.append(_spec_info(engine.model_name, engine))
    return {"models": results, "counters": spec_snapshot()["data"]}


@router.get("/memory-guard")
async def memory_guard_stats(request: Request) -> dict[str, Any]:
    """Memory admission statistics (holds, sheds, host pressure) of every loaded engine."""
    registry = request.app.state.registry
    _check_permission(request)

    engines = _collect_engines(registry)
    results = []
    for model_id, engine in engines:
        snapshot = getattr(engine, "memory_admission_snapshot", lambda: None)()
        if snapshot is not None:
            results.append({"model_id": model_id, **snapshot})
    if not results:
        return {"active": False}
    return {"active": True, "models": results}


@router.get("/memory-census")
async def memory_census(request: Request, min_mib: float = 64.0) -> dict[str, Any]:
    """Live MLX arrays of at least ``min_mib`` grouped by the object holding them."""
    _check_permission(request)
    from yunshu_engine.memory_census import census

    return census(min_mib=min_mib)


@router.get("/optimizations")
async def optimizations(request: Request) -> dict[str, Any]:
    """Engagement counters: how many times each optimization ran on the serving path (the same map as ``/v1/yunshu/status`` ``optimizations``)."""
    _check_permission(request)
    from yunshu_engine import engagement

    return {"object": "yunshu.optimizations", "optimizations": engagement.snapshot()}


@router.get("/weight-residency")
async def weight_residency(request: Request) -> dict[str, Any]:
    """Counters of weights that live on SSD (qwen4_exp PLE row lookups)."""
    _check_permission(request)
    from yunshu_engine.weight_residency import ple_lookup_stats

    return ple_lookup_stats()


@router.get("/kernel-fallbacks")
async def kernel_fallbacks(request: Request) -> dict[str, Any]:
    """Fused kernels that fell back to the upstream path: count and the first shape per kind."""
    _check_permission(request)
    from yunshu_engine import fallbacks

    return {"fallbacks": fallbacks.counts()}


@router.get("/ssd-cache")
async def ssd_cache_stats(request: Request) -> dict[str, Any]:
    """SSD tier of the prefix cache (APC) of every loaded engine: bytes, cap, queued writes, hits, writes, extra tiers."""
    registry = request.app.state.registry
    _check_permission(request)

    results = []
    for model_id, engine in _collect_engines(registry):
        snap_fn = getattr(engine, "apc_snapshot", None)
        snap = snap_fn() if callable(snap_fn) else None
        if not snap or snap.get("disk_max_bytes") is None:
            continue
        results.append(
            {
                "model_id": model_id,
                **{
                    key: snap.get(key)
                    for key in (
                        "disk_bytes",
                        "disk_max_bytes",
                        "disk_pending_bytes",
                        "disk_hits",
                        "disk_writes",
                        "disk_written_today_bytes",
                        "storage_tiers",
                    )
                },
            }
        )
    if not results:
        return {"active": False}
    return {"active": True, "models": results}


@router.get("/per-model")
async def per_model_stats(request: Request) -> dict[str, Any]:
    """Per-model request statistics."""
    _check_permission(request)
    try:
        from yunshu_engine.server_metrics import get_server_metrics

        metrics = get_server_metrics()
        model_ids = metrics.get_model_ids()
        result = {}
        for mid in model_ids:
            result[mid] = metrics.get_snapshot(model_id=mid)
        result["_summary"] = metrics.get_snapshot()
        return result
    except Exception:
        logger.debug("per-model stats unavailable", exc_info=True)
        return {"error": "server metrics not available", "engines": []}


# ---------------------------------------------------------------------------
# Aggregated endpoint — single HTTP call for all monitoring data
# ---------------------------------------------------------------------------

# Filled once by _register_endpoints() after the handlers below are defined (it names them), so it cannot be a literal
# table at import time; reset_endpoint_map() lets a test rebuild it.
_ENDPOINT_MAP: dict[str, Any] = {}


def reset_endpoint_map() -> None:
    """Empty the /all aggregation map and register the endpoints again."""
    _ENDPOINT_MAP.clear()
    _register_endpoints()


@router.get("/all")
async def all_monitoring_stats(request: Request) -> dict[str, Any]:
    """Aggregate all monitoring stats into a single response.

    Returns all monitoring data in one HTTP call, reducing the WebUI
    from 31 parallel fetches to 3-4.
    """
    _check_permission(request)
    # Mark request so sub-handlers skip redundant auth checks.
    request.state._monitoring_authed = True
    result: dict[str, Any] = {}
    for key, handler in _ENDPOINT_MAP.items():
        try:
            result[key] = await handler(request)
        except Exception:
            result[key] = None
    return result


def _register_endpoints() -> None:
    _ENDPOINT_MAP.clear()
    _ENDPOINT_MAP.update(
        {
            "spec_decode": spec_decode_stats,
            "kv_cache": kv_cache_stats,
            "requests": requests_stats,
            "memory_guard": memory_guard_stats,
            "ssd_cache": ssd_cache_stats,
            "per_model": per_model_stats,
        }
    )


_register_endpoints()


@metrics_router.get("/metrics", response_class=PlainTextResponse)
async def metrics(request: Request) -> str:
    """Prometheus exposition. Auth follows the app-wide bearer token (open when none is set)."""
    request.state._monitoring_authed = True
    return await prometheus_export(request)
