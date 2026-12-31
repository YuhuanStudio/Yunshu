"""Warm-up, local registration, load/download cancel and unload impact."""

from __future__ import annotations

import logging
import time
from typing import Any, cast

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ...auth_guard import check_permission as _check_permission
from ...console_contracts import ModelImpact
from ...x_yunshu import parse_keep_alive

router = APIRouter(tags=["yunshu"])

logger = logging.getLogger(__name__)


class WarmupRequest(BaseModel):
    model: str | None = None
    prompt: str | None = None
    messages: list[dict] | None = None
    keep_alive: str | int | float | None = None
    max_tokens: int = 1


@router.post("/yunshu/warmup")
async def warmup(req: WarmupRequest, request: Request) -> dict:
    """Load the model, run one tiny generation (kernel compile, allocator warm-up) and, when
    ``prompt`` / ``messages`` is given, leave that prefix in the prompt cache."""
    registry = request.app.state.registry
    _check_permission(
        request, "can_load_models"
    )  # it loads and pins, as /models/load does
    try:
        keep_alive = parse_keep_alive(req.keep_alive)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    manager = registry.model_manager
    model = req.model or registry.display_model_id
    engine = registry.get_engine()
    if not model and engine is not None:
        model = getattr(engine, "model_name", None)
    if not model:
        raise HTTPException(status_code=400, detail="model is required")

    t0 = time.perf_counter()
    loaded_now = False
    load_ms = 0.0
    generate = True
    if manager is not None:
        resolved = manager.resolve_model_id(model)
        entry = manager.get_entry(resolved) if resolved else None
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model '{model}' not found")
        loaded_now = not entry.is_loaded
        try:
            eng = await manager.get_engine(resolved)
            if hasattr(eng, "is_running") and not eng.is_running:
                await eng.start()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        load_ms = round((time.perf_counter() - t0) * 1000, 1)
        model = resolved
        generate = entry.model_type.name in ("LLM", "VLM")
        if keep_alive is not None:
            manager.set_keep_alive(resolved, keep_alive)

    body: dict[str, Any] = {
        "model": model,
        "messages": req.messages
        or [{"role": "user", "content": req.prompt or "Hello"}],
        "max_tokens": max(int(req.max_tokens), 1),
        "temperature": 0,
    }
    result: dict[str, Any] = {
        "object": "yunshu.warmup",
        "model": model,
        "loaded_now": loaded_now,
        "load_ms": load_ms,
        "keep_alive_s": keep_alive,
        "generated": False,
    }
    if generate:
        headers = {}
        for h in ("authorization", "x-api-key"):
            if request.headers.get(h):
                headers[h] = request.headers[h]
        from ...loopback import self_base

        base = self_base(request)
        t1 = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                base_url=base, headers=headers, timeout=None
            ) as client:
                resp = await client.post("/v1/chat/completions", json=body)
            if resp.status_code == 200:
                data = resp.json()
                result["generated"] = True
                result["x_yunshu"] = data.get("x_yunshu")
            else:
                result["warning"] = (
                    f"warm-up generation failed: HTTP {resp.status_code}"
                )
        except Exception as exc:
            result["warning"] = f"warm-up generation failed: {exc}"
        result["warmup_ms"] = round((time.perf_counter() - t1) * 1000, 1)
    return result


class RegisterLocalRequest(BaseModel):
    model: str
    path: str


@router.post("/yunshu/models/register")
async def register_local(req: RegisterLocalRequest, request: Request) -> dict:
    """Register a local checkpoint or HF snapshot directory without loading or copying weights."""
    import asyncio
    import json
    from pathlib import Path

    from yunshu_engine.model_discovery import weights_complete

    from ...ollama_models import manager_for, model_link, registered_entry

    manager = manager_for(request, "can_load_models")
    model_link(req.model)  # validate the identifier; no filesystem mutation
    if registered_entry(manager, req.model):
        raise HTTPException(409, "Model already registered")

    def validate():
        from yunshu_engine.model_discovery import estimate_model_size, model_type_of

        path = Path(req.path).expanduser().resolve(strict=True)
        # as given too: a folder of the Hugging Face cache is named by its place there, not by where it links to
        asked = Path(req.path).expanduser().absolute()
        config_file = path / "config.json"
        config = json.loads(config_file.read_text()) if config_file.exists() else {}
        if not isinstance(config, dict):
            raise ValueError("config.json must be an object")
        if (
            not isinstance(config.get("model_type"), str)
            or not str(config["model_type"]).strip()
        ):
            # speech and picture models often name none (Kokoro), or have no config at all (mflux folders): the
            # rule that finds them in the models directory decides
            if model_type_of(asked).name not in ("TTS", "ASR", "IMAGE_GEN"):
                raise ValueError("config.json requires a model_type")
            complete, reason = weights_complete(path)
            if not complete:
                raise ValueError(reason)
            return asked, estimate_model_size(path)
        weight_files = list(path.glob("*.safetensors"))
        index = path / "model.safetensors.index.json"
        if index.exists():
            index_config = json.loads(index.read_text())
            weight_map = (
                index_config.get("weight_map")
                if isinstance(index_config, dict)
                else None
            )
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("weights index requires a nonempty weight_map")
            for shard in weight_map.values():
                if (
                    not isinstance(shard, str)
                    or not shard.endswith(".safetensors")
                    or Path(shard).is_absolute()
                    or ".." in Path(shard).parts
                    or not (path / shard).is_file()
                ):
                    raise ValueError("invalid or missing weights index shard")
            # HF snapshot shards legitimately point outside snapshots/ into blobs/.
            weight_files = [path / name for name in set(weight_map.values())]
        import importlib.metadata
        import re

        from yunshu_engine.model_manager import canonical_model_type

        kind = canonical_model_type(config["model_type"].lower().replace("-", "_"))
        if not re.fullmatch(r"[a-z0-9_]+", kind):
            raise ValueError("invalid model_type")
        supported = False
        for package, prefix in (
            ("mlx-lm", "mlx_lm/models"),
            ("mlx-vlm", "mlx_vlm/models"),
            ("mlx-audio", "mlx_audio"),
        ):
            try:
                files = importlib.metadata.distribution(package).files or []
            except importlib.metadata.PackageNotFoundError:
                continue
            if any(
                str(f) == f"{prefix}/{kind}.py"
                or str(f).startswith(f"{prefix}/{kind}/")
                or (package == "mlx-audio" and f"/models/{kind}/" in str(f))
                for f in files
            ):
                supported = True
                break
        if not supported:
            raise ValueError("model_type has no installed MLX implementation")
        complete, reason = weights_complete(path)
        if not complete:
            raise ValueError(reason)
        size = sum(f.stat().st_size for f in weight_files)
        return path, size

    try:
        path, size = await asyncio.to_thread(validate)
        if registered_entry(manager, req.model):
            raise HTTPException(409, "Model already registered")
        manager.register_model(req.model, str(path), estimated_bytes=int(size * 1.8))
    except (OSError, ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from None
    entry = manager.get_entry(req.model)
    return {
        "object": "yunshu.model",
        "id": req.model,
        "path": str(path),
        "type": entry.model_type.name,
        "loaded": False,
    }


@router.delete("/yunshu/models/register/{model_id:path}")
async def unregister_local(model_id: str, request: Request) -> dict:
    """Remove an unloaded registration only; checkpoint files and HF cache are preserved."""
    from ...ollama_models import manager_for

    manager = manager_for(request, "can_unload_models")
    try:
        removed = manager.unregister_model(model_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    if not removed:
        raise HTTPException(404, "Model not registered")
    return {"object": "yunshu.model", "id": model_id, "status": "unregistered"}


class CancelModelRequest(BaseModel):
    model: str


@router.post("/yunshu/models/cancel")
async def cancel_model_operation(req: CancelModelRequest, request: Request) -> dict:
    """Cancel a pending load/download cooperatively; executing work is safely drained before cleanup."""
    from ...ollama_models import cancel_download, manager_for

    manager = manager_for(request, "can_load_models")
    loading = manager.cancel_load(req.model)
    downloading = cancel_download(req.model)
    if not loading and not downloading:
        raise HTTPException(404, "No in-progress load or download")
    return {
        "object": "yunshu.model",
        "id": req.model,
        "status": "cancelling",
        "load": loading,
        "download": downloading,
    }


@router.get("/yunshu/models/impact", response_model=ModelImpact)
async def model_impact(request: Request, model: str) -> dict:
    """Advisory load eviction preview and actual non-forced unload policy."""
    registry = request.app.state.registry
    _check_permission(request, "can_manage_models")
    manager = registry.model_manager
    if manager is None:
        raise HTTPException(409, "Model management requires multi-model mode")
    try:
        return cast(dict, manager.console_impact(model))
    except KeyError:
        raise HTTPException(404, "Model not found") from None
