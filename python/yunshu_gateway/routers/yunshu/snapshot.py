"""Live-state readers behind the console views (models, memory, requests, GPU busy time)."""

from __future__ import annotations

import logging
import os
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

from yunshu_engine import model_offer
from yunshu_engine.model_discovery import model_type_of
from yunshu_engine.model_manager import ModelType, model_kind
from yunshu_engine.request_tracker import get_request_tracker
from yunshu_engine.serving.work_scheduler import WorkClass
from yunshu_engine.units import put_gb

from ... import modality_metrics
from ...x_yunshu import (
    progress_payload,
    registry,
    served_model,
    waits_for_interactive,
)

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


# Lazy cache (not a table): one model's memory block is recomputed at most every 2 s, however often the console polls.
# Weak reference to the engine: an unloaded engine must not be kept alive by its display block.
_MEMORY_BLOCKS: dict[int, tuple[float, Any, dict[str, Any]]] = {}


def _model_memory(engine: Any, estimated_bytes: int | None) -> dict[str, Any]:
    """The per-model memory block, at most 2 s old (status is polled every second; the counters need no more)."""
    now = time.monotonic()
    hit = _MEMORY_BLOCKS.get(id(engine))
    if (
        hit is not None
        and now - hit[0] < 2.0
        and hit[1] is not None
        and hit[1]() is engine
    ):
        return dict(hit[2])
    block = _model_memory_uncached(engine, estimated_bytes)
    try:
        ref = weakref.ref(engine)
    except TypeError:  # not weak-referenceable: no caching
        return block
    for key in [k for k, v in _MEMORY_BLOCKS.items() if v[1]() is None]:
        del _MEMORY_BLOCKS[key]  # engines that were unloaded since
    _MEMORY_BLOCKS[id(engine)] = (now, ref, dict(block))
    return block


def _model_memory_uncached(engine: Any, estimated_bytes: int | None) -> dict[str, Any]:
    """Unified memory this one model holds: weights (measured from the parameter arrays, else the manager's estimate),
    prefix-cache RAM and live KV. A part with no counter is ``None``; ``estimated`` says the weights are a plan."""
    from ... import memory_ledger as ledger

    measured = ledger.measured_weight_bytes(engine) if engine is not None else None
    weights = measured if measured is not None else (estimated_bytes or None)
    apc = None
    snap = ledger._apc_snapshot(engine) if engine is not None else None
    if snap:
        apc = (snap.get("resident_bytes") or 0) + (snap.get("warm_bytes") or 0)
    kv = None
    fn = getattr(engine, "live_kv_bytes", None)
    if callable(fn):
        try:
            got = fn()
            kv = got[0] if got is not None else None
        except Exception:  # noqa: BLE001 - display only
            logger.debug("live kv bytes failed", exc_info=True)
    parts = [v for v in (weights, apc, kv) if v]
    return {
        "weights_bytes": weights,
        "weights_estimated": measured is None and weights is not None,
        "apc_bytes": apc,
        "kv_bytes": kv,
        "total_bytes": sum(parts) if parts else None,
    }


def _activity_by_model(
    rows: list[dict[str, Any]], kind: str, model_id: str
) -> dict[str, Any]:
    active = sum(1 for r in rows if r.get("model") == model_id)
    return modality_metrics.activity(
        model_id, modality_metrics.modality_of_kind(kind), active=active
    )


def _identity_of(
    model_id: str, path: str | None, model_type: ModelType | None, kept: Any = None
) -> dict[str, Any]:
    """The human identity of a model for the console: display name, developer, family, parameters, quantisation and
    the modalities the checkpoint takes in and gives out (a card derived from config.json, cached per checkpoint)."""
    from yunshu_gateway.model_cards import _safe_card

    if not path:
        from yunshu_engine.model_identity import identity

        ident = identity(model_id)
        return {
            "display_name": ident["display_name"],
            "developer": ident["developer"],
            "developer_hf_owner": ident["developer_hf_owner"],
            "family_name": ident["family_name"],
        }
    card = _safe_card(
        path, model_id=model_id, model_type_name=model_type.name if model_type else None
    )
    q = card.quantization or {}
    return {
        "card_kind": card.kind,
        "display_name": card.display_name,
        "developer": card.developer,
        "developer_hf_owner": card.developer_hf_owner,
        "family_name": card.family_name,
        "parameters": card.parameters,
        "quantization": {"bits": q.get("bits"), "group_size": q.get("group_size")}
        if q
        else None,
        "input_modalities": card.input_modalities,
        "output_modalities": card.output_modalities,
        "checkpoint_modalities": card.checkpoint_modalities,
        "support": card.support,
        "context_length": (card.context or {}).get("length"),
    }


def _models(
    engine_registry: EngineRegistry,
    active: list[dict[str, Any]] | None = None,
    left_out: dict[str, tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    manager = engine_registry.model_manager
    rows: list[dict[str, Any]] = []
    active = active if active is not None else []
    if manager is not None:
        now = time.monotonic()
        for e in manager.list_entries():
            if e.model_id in (left_out or {}):
                continue
            ka = manager.effective_keep_alive(e)
            who = _identity_of(
                e.model_id,
                getattr(e, "model_path", None),
                e.model_type,
                model_offer.kept_card(manager, e.model_id),
            )
            kind = model_kind(e.model_type, e.engine if e.is_loaded else None)
            card_kind = who.get("card_kind")  # stays in the row: what the model is
            if kind in ("llm", "vlm") and card_kind in ("embedding", "reranker"):
                # Qwen3-Embedding / -Reranker load through the LLM engine; the checkpoint says what they are.
                kind = card_kind
            rows.append(
                {
                    "id": e.model_id,
                    "model": e.model_id,
                    "unload_in_flight_policy": "reject",
                    "kind": kind,
                    **who,
                    "loaded": e.is_loaded,
                    "loading": e.is_loading,
                    # what a load of it waits for now
                    "waits_for": e.waits_for,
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
            if e.is_loaded:
                from yunshu_engine.fish_notice import fish_audio_notice

                fish_path = getattr(e, "model_path", None)
                rows[-1]["fish_audio_notice"] = (
                    fish_audio_notice(fish_path) if fish_path else None
                )
                rows[-1]["memory"] = _model_memory(e.engine, e.estimated_bytes)
                # drafting mode now, and whether it was measured here (spec_calibrate)
                state = getattr(e.engine, "spec_state", None)
                rows[-1]["speculative"] = state() if callable(state) else None
                # B-362: which fast paths this model carries, in words (the status route)
                paths = getattr(e.engine, "path_state", None)
                rows[-1]["paths"] = paths() if callable(paths) else None
                # why its next first token may be slow: {at, by, bytes_at_most}
                rows[-1]["memory_taken"] = manager.taken_from(e)
                # an agent runs its tools: this idle model is unloaded last for so long yet
                rows[-1]["expected_back_s"] = (
                    round(manager.expected_back_s(e), 1) or None
                )
                rows[-1]["activity"] = _activity_by_model(
                    active, rows[-1]["kind"], e.model_id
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
        mid = rows[-1]["id"]
        if rows[-1]["loaded"]:
            from yunshu_engine.fish_notice import fish_audio_notice

            path = getattr(engine, "_model_path", None)
            rows[-1]["fish_audio_notice"] = fish_audio_notice(path) if path else None
            rows[-1]["memory"] = _model_memory(engine, None)
            rows[-1]["activity"] = _activity_by_model(active, rows[-1]["kind"], mid)
            # B-362: which fast paths this model carries, in words (the status route)
            pstate = getattr(engine, "path_state", None)
            rows[-1]["paths"] = pstate() if callable(pstate) else None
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
        # who sent it (``owner`` or ``key:<id>``, never the key itself): lets a background scheduler tell the
        # operator's own requests from its worker agents' (gpuq ``background_actors``)
        actor = (getattr(info, "scope_state", None) or {}).get("actor")
        if actor:
            row["actor"] = actor
        gen = info.gen
        if gen is not None:
            row["engine_request_id"] = gen.request_id
            row["cancelled"] = gen.cancel_event.is_set()
        out.append(row)
    for call in modality_metrics.ledger.active_calls():
        row = {
            "request_id": call.request_id,
            "phase": "running",
            "modality": call.modality,
            "model": served_model(engine_registry, call.model),
            "class": call.work.name,
            "elapsed_s": round(time.perf_counter() - call.arrived, 2),
            "path": call.path,
            "stream": False,
            **_stands_still(call.work),
        }
        if call.actor:
            row["actor"] = call.actor
        out.append(row)
    known = {r.get("engine_request_id") for r in out}
    # Generations that did not come through a tracked HTTP path (batch jobs, Ollama proxy).
    for gen in tracker.all_active():
        if gen.request_id not in known and gen.client_request_id not in {
            r["request_id"] for r in out
        }:
            work = gen.cancel_event.work  # type: ignore[attr-defined]
            out.append(
                {
                    "request_id": gen.client_request_id or gen.request_id,
                    "engine_request_id": gen.request_id,
                    "phase": "running",
                    "model": served_model(engine_registry, gen.model),
                    "class": work.name,
                    "elapsed_s": round(gen.elapsed_s, 2),
                    **waits_for_interactive(work),
                }
            )
    return out


def _stands_still(work: WorkClass) -> dict[str, str]:
    """A call that is no row says itself whether it stands still: a short one is a single step and does not stop."""
    return waits_for_interactive(work) if work.waits else {}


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
