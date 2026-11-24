"""Live-state readers behind the console views (models, memory, requests, GPU busy time)."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from yunshu_engine.model_discovery import model_type_of
from yunshu_engine.model_manager import ModelType, model_kind
from yunshu_engine.request_tracker import get_request_tracker
from yunshu_engine.units import put_gb

from ...x_yunshu import progress_payload, registry, served_model

if TYPE_CHECKING:
    from ...registry import EngineRegistry

logger = logging.getLogger(__name__)

STARTED = time.monotonic()


def _memory() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import mlx.core as mx

        put_gb(out, "active", mx.get_active_memory())
        put_gb(out, "cache", mx.get_cache_memory())
        put_gb(out, "peak", mx.get_peak_memory())
    except Exception:
        logger.debug("mlx memory unavailable", exc_info=True)
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        put_gb(out, "total", total, 1)
        if "active_bytes" in out and total:
            out["pressure"] = round(out["active_bytes"] / total, 3)
    except (ValueError, OSError, AttributeError):
        pass
    from yunshu_engine.footprint_sampler import self_footprint_bytes

    footprint = self_footprint_bytes()
    if footprint:
        put_gb(out, "footprint", footprint)
    return out


# Lazy cache (not a table): a checkpoint's on-disk size is stat'ed once per path, on first use.
_WEIGHT_GB: dict[str, float | None] = {}


def reset_weights_cache() -> None:
    """Forget every cached checkpoint size (tests, and a model directory replaced in place)."""
    _WEIGHT_GB.clear()


def _weights_gb(model_path: str | None) -> float | None:
    """On-disk safetensors size of a checkpoint in GB, stat'ed once per path."""
    if not model_path:
        return None
    if model_path not in _WEIGHT_GB:
        total = 0
        try:
            total = sum(
                f.stat().st_size for f in Path(model_path).rglob("*.safetensors")
            )
        except OSError:
            total = 0
        _WEIGHT_GB[model_path] = round(total / 1e9, 1) if total else None
    return _WEIGHT_GB[model_path]


def _models(engine_registry: EngineRegistry) -> list[dict[str, Any]]:
    manager = engine_registry.model_manager
    rows: list[dict[str, Any]] = []
    if manager is not None:
        now = time.monotonic()
        for e in manager.list_entries():
            ka = manager.effective_keep_alive(e)
            rows.append(
                {
                    "id": e.model_id,
                    "model": e.model_id,
                    "unload_in_flight_policy": "reject",
                    "kind": model_kind(e.model_type, e.engine if e.is_loaded else None),
                    "loaded": e.is_loaded,
                    "loading": e.is_loading,
                    "pinned": e.is_pinned,
                    "size_gb": round(e.estimated_bytes / (1 << 30), 1),
                    "size_bytes": int(e.estimated_bytes),
                    "idle_s": round(now - e.last_access, 1)
                    if e.is_loaded and e.last_access
                    else None,
                    "keep_alive_s": ka,
                    "expires_in_s": (
                        round(x, 1)
                        if (x := manager.expires_in(e)) is not None
                        else None
                    ),
                    "error": e.load_error,
                }
            )
        return rows
    engine = engine_registry.get_engine()
    if engine is not None:
        rows.append(
            {
                "id": engine_registry.display_model_id
                or getattr(engine, "model_name", None),
                "model": engine_registry.display_model_id
                or getattr(engine, "model_name", None),
                "unload_in_flight_policy": "unsupported",
                "kind": model_kind(
                    model_type_of(path)
                    if (path := getattr(engine, "_model_path", None))
                    else ModelType.LLM,
                    engine,
                ),
                "loaded": bool(getattr(engine, "is_loaded", False)),
                "loading": False,
                "pinned": True,  # single-model mode never frees its model
                "size_gb": _weights_gb(getattr(engine, "_model_path", None)),
                "keep_alive_s": None,
                "expires_in_s": None,
            }
        )
    return rows


def _requests(engine_registry: EngineRegistry) -> list[dict[str, Any]]:
    tracker = get_request_tracker()
    out = []
    for info in registry.active():
        row = progress_payload(info)
        alias = getattr(info.gen, "model", None) or info.model
        row["model"] = served_model(engine_registry, alias)
        if alias and alias != row["model"]:
            row["model_alias"] = alias
        row["path"] = info.path
        row["stream"] = info.stream
        gen = info.gen
        if gen is not None:
            row["engine_request_id"] = gen.request_id
            row["cancelled"] = gen.cancel_event.is_set()
        out.append(row)
    known = {r.get("engine_request_id") for r in out}
    # Generations that did not come through a tracked HTTP path (batch jobs, Ollama proxy).
    for gen in tracker.all_active():
        if gen.request_id not in known and gen.client_request_id not in {
            r["request_id"] for r in out
        }:
            out.append(
                {
                    "request_id": gen.client_request_id or gen.request_id,
                    "engine_request_id": gen.request_id,
                    "phase": "running",
                    "model": served_model(engine_registry, gen.model),
                    "elapsed_s": round(gen.elapsed_s, 2),
                }
            )
    return out


def _orphans() -> dict[str, Any]:
    """Generations whose client left and that wait for an identical retry (they still
    decode and hold KV until adopted or expired), plus adoption counters."""
    from yunshu_engine.orphan_adoption import get_registry

    return get_registry().stats()


def _gpu_busy(engine_registry: EngineRegistry) -> dict[str, Any]:
    """Cumulative GPU-busy seconds and idle fraction per loaded engine (the idle fraction is
    since the runner was built; take two ``busy_seconds`` samples for a window). An engine that
    does not account busy time is absent, not zero."""
    from ..monitoring import _collect_engines

    out: dict[str, Any] = {}
    try:
        for model_id, engine in _collect_engines(engine_registry):
            fn = getattr(engine, "busy_snapshot", None)
            snap = fn() if callable(fn) else None
            if snap:
                out[model_id] = snap
    except Exception:
        logger.debug("busy snapshot failed", exc_info=True)
    return out


def _observe_on() -> bool:
    from yunshu_engine import settings as _settings

    return _settings.get_bool("YUNSHU_OBSERVE")
