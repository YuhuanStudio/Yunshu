from __future__ import annotations

"""OpenAI Models API compatible router."""

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request

from yunshu_engine.exceptions import ModelLoadError

from ..registry import load_reason

logger = logging.getLogger(__name__)

from pydantic import BaseModel, model_validator

from yunshu_engine import model_offer, settings
from yunshu_engine.exceptions import ServingPausedError
from yunshu_engine.memory_admission import MemoryBusyError
from yunshu_gateway.audit import log_operation, resolve_actor

from ..auth_guard import check_permission as _check_permission

router = APIRouter(tags=["models"])
#: routes without the /v1 prefix (LiteLLM serves both spellings)
litellm_router = APIRouter(tags=["models"])


def check_model_access(request: Request, model: str | None) -> None:
    """No-op model-access gate (retained as a stable call seam).

    There is no per-key model isolation (single-owner model: every
    authenticated key may use every model). Kept so the
    many model-serving routes that call it stay unchanged.
    """
    return None


# Guard against concurrent load/unload of the same model
_model_ops_lock = asyncio.Lock()
_model_ops_inflight: set[str] = set()


class LoadModelRequest(BaseModel):
    model: str
    # true: keep the model resident (pressure eviction and keep-alive expiry skip a pinned model); false: release the pin
    # (the model is evictable and expires by its keep-alive again); absent: leave the pin as it is
    pin: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _accept_model_id_alias(cls, data):
        """Accept 'model_id' as an alias for 'model' (doc parity).

        If both are provided, 'model' wins (explicit canonical name).
        """
        if isinstance(data, dict):
            if not data.get("model") and data.get("model_id"):
                data = dict(data)
                data["model"] = data["model_id"]
        return data


def _can_inspect_residency(request: Request) -> bool:
    role = getattr(request.state, "role", None)
    if role == "admin":
        return True  # legacy authenticated adapters
    if role != "owner":
        return False
    # Middleware also stamps owner on unprotected local requests. That identity
    # alone must not turn public model metadata into authenticated detail.
    token = settings.get("YUNSHU_AUTH_TOKEN")
    auth = request.headers.get("Authorization", "")
    presented = (
        auth[7:] if auth.startswith("Bearer ") else request.headers.get("x-api-key")
    )
    from yunshu_common.token_compare import tokens_equal

    return bool(token and presented and tokens_equal(presented, token))


def _model_payload(card, entry, authenticated: bool) -> dict:
    """One ``/v1/models`` item: the card in every wire format, plus admin-only detail."""
    from ..model_card_formats import openai_model

    item = openai_model(card, detailed=authenticated)
    if authenticated and entry is not None:
        own = item.setdefault("yunshu", {})
        own["loaded"] = entry.is_loaded
        own["size_gb"] = round(entry.estimated_bytes / (1 << 30), 1)
        own["size_bytes"] = int(entry.estimated_bytes)
        if entry.is_loaded and entry.engine is not None:
            try:
                stats = (
                    entry.engine.get_stats()
                    if hasattr(entry.engine, "get_stats")
                    else {}
                )
                own["stats"] = stats
            except Exception:
                logger.debug(f"failed to get stats for {entry.model_id}", exc_info=True)
    return item


@router.get("/models")
async def list_models(request: Request) -> dict:
    """List available models (OpenAI + Anthropic compatible, with the full model card).

    Every item carries the OpenAI fields, the Anthropic ``ModelInfo`` fields, the OpenRouter /
    vLLM / LM Studio metadata fields and the complete card under ``yunshu`` (see
    ``yunshu_engine/model_card.py``). Loaded state, size and engine stats are only included for
    authenticated requests.
    """
    registry = request.app.state.registry
    from ..model_cards import all_cards, entry_card

    # Static-token authentication uses the single-owner role; retain legacy admin stubs.
    _authenticated = _can_inspect_residency(request)
    manager = registry.model_manager
    models = []
    if manager is not None:
        entries = manager.list_entries()
        offer = await model_offer.lists(manager, fresh=True)
        # Anthropic clients (Claude Code's /model) offer what they list for chat
        chat_only = "anthropic-version" in request.headers
        for entry in entries:
            if entry.model_id in offer.left_out:
                continue
            base = offer.cards.get(entry.model_id)
            if base is None:  # the disk has not answered for this one yet
                continue
            card = entry_card(entry, base)
            if chat_only and card.kind not in model_offer.CHAT_KINDS:
                continue
            item = _model_payload(card, entry, _authenticated)
            if entry.model_id in offer.unknown and getattr(card, "kind", "") == "chat":
                item.setdefault("yunshu", {})["unrecognised"] = True
            models.append(item)
    else:
        cards = await asyncio.to_thread(all_cards, registry)
        models = [_model_payload(c, None, _authenticated) for c in cards]
    result = {
        "object": "list",
        "data": models,
        "has_more": False,
        "first_id": models[0]["id"] if models else None,
        "last_id": models[-1]["id"] if models else None,
    }
    # Registry stats are not part of the public list (they would leak global counters).
    if manager is not None and _authenticated:
        try:
            from yunshu_engine.model_registry import get_registry

            result["yunshu"] = {"registry": get_registry().get_stats()}
        except Exception:
            logger.debug("model_registry stats unavailable", exc_info=True)
    return result


# LiteLLM's ``mode`` words (types/utils.py ModelInfoBase; ``rerank`` is its cost map's). A classifier has none.
_LITELLM_MODES = {
    "chat": "chat",
    "vlm": "chat",
    "omni": "chat",
    "embedding": "embedding",
    "reranker": "rerank",
    "image": "image_generation",
    "video": "video_generation",
    "asr": "audio_transcription",
    "tts": "audio_speech",
    "ocr": "ocr",
    "decision": "decisions",
    "sts": "realtime",
}


def _litellm_row(item: dict) -> dict:
    """One row of LiteLLM's ``/model/info``, from the listed entry and its card."""
    card = item.get("yunshu") or {}
    ins = card.get("input_modalities") or []
    info = {
        "id": item["id"],
        "db_model": False,
        "key": item["id"],
        "litellm_provider": "openai",
        "mode": _LITELLM_MODES.get(card.get("kind") or ""),
        "supported_endpoints": (card.get("api") or {}).get("endpoints"),
        "max_input_tokens": item.get("max_input_tokens"),
        "max_output_tokens": item.get("max_tokens"),
        "max_tokens": item.get("max_tokens"),
        "input_cost_per_token": 0,
        "output_cost_per_token": 0,
        "supports_vision": "image" in ins and card.get("kind") in ("vlm", "omni"),
        "supports_audio_input": "audio" in ins,
        "supports_audio_output": "audio" in (card.get("output_modalities") or []),
        "supports_function_calling": bool((card.get("tools") or {}).get("supported")),
        "supports_reasoning": bool((card.get("reasoning") or {}).get("supported")),
        "supports_response_schema": bool(
            (card.get("structured_output") or {}).get("json_schema")
        ),
        "output_vector_size": (card.get("embeddings") or {}).get("dimensions")
        if card.get("kind") == "embedding"
        else None,
    }
    return {
        "model_name": item["id"],
        "litellm_params": {"model": item["id"]},
        "model_info": {k: v for k, v in info.items() if v is not None},
    }


@litellm_router.get("/model/info")
@litellm_router.get("/v1/model/info")
async def model_info(request: Request, litellm_model_id: str | None = None) -> dict:
    """LiteLLM's model info list, as other gateways and Open WebUI ask it. Same models and rules as ``/v1/models``."""
    rows = [_litellm_row(m) for m in (await list_models(request))["data"]]
    if litellm_model_id is not None:
        rows = [r for r in rows if r["model_info"]["id"] == litellm_model_id]
    return {"data": rows}


@router.get("/models/{model_id:path}")
async def get_model(model_id: str, request: Request) -> dict:
    """Get one model with its full card (404 when unknown)."""
    registry = request.app.state.registry
    from ..model_cards import find_card

    _check_permission(request, "can_infer")
    if manager := registry.model_manager:
        await model_offer.lists(manager)
        card = find_card(registry, model_id)
    else:
        card = await asyncio.to_thread(find_card, registry, model_id)
    if card is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    manager = registry.model_manager
    entry = (
        manager.get_entry(manager.resolve_model_id(model_id) or model_id)
        if manager is not None
        else None
    )
    item = _model_payload(card, entry, _can_inspect_residency(request))
    if entry is not None:
        item.pop("stats", None)  # detail view: the card is enough
    return item


@router.post("/models/load")
async def load_model(req: LoadModelRequest, request: Request) -> dict:
    """Load a model; fixed text/VLM checkpoints require model-manager mode."""
    registry = request.app.state.registry
    actor = resolve_actor(request)
    _check_permission(request, "can_load_models")
    if not req.model or not req.model.strip():
        log_operation(
            "model_load", req.model or "", "failure", actor=actor, detail="empty_model"
        )
        raise HTTPException(status_code=400, detail="model field cannot be empty")

    # Guard against concurrent load/unload of the same model
    async with _model_ops_lock:
        if req.model in _model_ops_inflight:
            log_operation(
                "model_load",
                req.model,
                "failure",
                actor=actor,
                detail="already_inflight",
            )
            raise HTTPException(
                status_code=409,
                detail=f"Model '{req.model}' is already being loaded or unloaded",
            )
        _model_ops_inflight.add(req.model)

    try:
        manager = registry.model_manager

        if manager is not None:
            try:
                engine = await manager.get_engine(req.model)
                if hasattr(engine, "is_running") and not engine.is_running:
                    await engine.start()
                if req.pin is not None:
                    manager.set_pinned(
                        manager.resolve_model_id(req.model) or req.model, req.pin
                    )
                log_operation("model_load", req.model, "success", actor=actor)
                return {
                    "status": "loaded",
                    "model": req.model,
                    **({"pinned": req.pin} if req.pin is not None else {}),
                }
            except KeyError:
                log_operation(
                    "model_load",
                    req.model,
                    "failure",
                    actor=actor,
                    detail="not_registered",
                )
                raise HTTPException(
                    status_code=404, detail=f"Model '{req.model}' not registered"
                ) from None
            except HTTPException:
                raise
            except (ServingPausedError, MemoryBusyError):
                raise  # 503 + Retry-After (error_handlers), not a load failure
            except Exception as e:
                logger.error(f"Model load error: {e}", exc_info=True)
                log_operation(
                    "model_load", req.model, "failure", actor=actor, detail=str(e)[:120]
                )
                # Surface load-time RuntimeErrors verbatim: these are
                # deliberate "model unsupported in this build" errors raised by
                # engines (e.g. quantize shape mismatches for 4-bit Omni)
                # and the user needs the precise reason, not "Model loading
                # failed".
                if isinstance(e, (ModelLoadError, ImportError)):
                    # written for the person: what is missing and how to get it
                    raise HTTPException(
                        status_code=503,
                        detail=f"Model '{req.model}' failed to load{load_reason(e)}",
                    ) from None
                if isinstance(e, RuntimeError):
                    raise HTTPException(
                        status_code=400, detail=f"Model loading failed: {e}"
                    ) from None
                raise HTTPException(
                    status_code=500, detail="Model loading failed"
                ) from None

        # Single-engine mode
        engine = registry.get_engine()
        if engine is None:
            log_operation(
                "model_load",
                req.model,
                "failure",
                actor=actor,
                detail="engine_not_initialized",
            )
            raise HTTPException(status_code=503, detail="Engine not initialized")

        from yunshu_engine.engine import Engine

        if isinstance(engine, Engine):
            log_operation(
                "model_load",
                req.model,
                "failure",
                actor=actor,
                detail="single_engine_fixed_checkpoint",
            )
            raise HTTPException(
                status_code=400,
                detail="Single-engine load not supported for a fixed checkpoint — use model manager",
            )
        from yunshu_engine.engine_work import run_unowned

        await run_unowned(engine.load, req.model)
        await engine.start()

        log_operation("model_load", req.model, "success", actor=actor)
        return {"status": "loaded", "model": req.model}
    finally:
        async with _model_ops_lock:
            _model_ops_inflight.discard(req.model)


@router.post("/models/unload/{model_id:path}")
async def unload_model(model_id: str, request: Request) -> dict:
    """Unload a model and release memory."""
    registry = request.app.state.registry
    actor = resolve_actor(request)
    _check_permission(request, "can_unload_models")
    # Guard against concurrent load/unload of the same model
    async with _model_ops_lock:
        if model_id in _model_ops_inflight:
            log_operation(
                "model_unload",
                model_id,
                "failure",
                actor=actor,
                detail="already_inflight",
            )
            raise HTTPException(
                status_code=409,
                detail=f"Model '{model_id}' is already being loaded or unloaded",
            )
        _model_ops_inflight.add(model_id)

    try:
        manager = registry.model_manager
        if manager is None:
            log_operation(
                "model_unload",
                model_id,
                "failure",
                actor=actor,
                detail="multi_model_not_active",
            )
            raise HTTPException(status_code=400, detail="Multi-model mode not active")

        # Resolve aliases / case / org-prefix the way retrieve and
        # inference do, so unloading by an id that successfully ran chat doesn't 404.
        # Keep `model_id` as the raw key the _model_ops_inflight set was keyed on
        # (the finally block discards it) — only the entry/unload use the resolved id.
        _resolved_id = manager.resolve_model_id(model_id) or model_id
        entry = manager.get_entry(_resolved_id)
        if entry is None:
            log_operation(
                "model_unload", model_id, "failure", actor=actor, detail="not_found"
            )
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

        # Safety: refuse unload if the engine has active requests that would
        # crash when the model is torn down mid-generation.
        if entry.is_loaded and entry.engine is not None:
            # Engines expose has_active_requests() — a
            # getattr(engine,'_active_requests',0) would read a NON-EXISTENT attribute
            # (always 0), leaving this safety net dead so an unload could tear the
            # model down mid-generation (use-after-unload crash).
            try:
                active = entry.engine.has_active_requests()
            except Exception:
                active = False
            if active:
                # NOTE: do NOT modify _model_ops_inflight here — the finally
                # block handles cleanup under the lock.  Modifying the set
                # without the lock is a race with concurrent load/unload.
                log_operation(
                    "model_unload",
                    model_id,
                    "failure",
                    actor=actor,
                    detail="active_requests",
                )
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot unload '{model_id}': active requests in progress. Wait for them to complete or cancel them first.",
                )

        # Honor the manager's return value. The router's has_active_requests
        # pre-check (above) and the manager's own locked re-check sit either side
        # of a TOCTOU window: a request can start in between, so the manager may REFUSE
        # the unload (returns False) even though the pre-check passed. The result was
        # discarded and we always reported "unloaded" — telling the client a still-loaded,
        # actively-serving model was gone. A False also covers already-unloaded/not-found.
        _unloaded = await manager.unload_model(_resolved_id)
        if not _unloaded:
            log_operation(
                "model_unload",
                model_id,
                "skipped",
                actor=actor,
                detail="in_use_or_absent",
            )
            raise HTTPException(
                status_code=409,
                detail=f"Model '{model_id}' was not unloaded — it became active or was already unloaded. Retry after in-flight requests complete.",
            )
        log_operation("model_unload", model_id, "success", actor=actor)
        return {"status": "unloaded", "model": model_id, "in_flight_policy": "reject"}
    except HTTPException:
        raise
    except Exception as e:
        log_operation(
            "model_unload", model_id, "failure", actor=actor, detail=str(e)[:120]
        )
        raise
    finally:
        async with _model_ops_lock:
            _model_ops_inflight.discard(model_id)
