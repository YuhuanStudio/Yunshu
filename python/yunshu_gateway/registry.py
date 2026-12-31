"""EngineRegistry: the engines a gateway app serves, held on ``app.state.registry``.

Two modes share it. Single-engine mode pins one engine with ``set_engine``; multi-model mode holds a
``ModelManager`` (LRU eviction, aliases) built by ``init_model_manager``. Request-bound code reads
``request.app.state.registry``; code that runs outside a request is handed the registry.
"""

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, cast

from fastapi import HTTPException

from yunshu_engine import settings
from yunshu_engine.engine_protocols import ModelPool
from yunshu_engine.exceptions import ModelLoadError, ServingPausedError
from yunshu_engine.memory_admission import MemoryBusyError
from yunshu_engine.model_manager import ModelManager

logger = logging.getLogger(__name__)

# Any engine a model can be served by: Engine for every chat model, or a modality engine
# (audio, image, OCR, embedding, ...).
Engine = Any


def load_reason(exc: BaseException, other: str = "; see the server log") -> str:
    """The end of "Model 'x' failed to load": the reason where it is written for the person who asked (a load error, a
    missing package with the command that installs it), else ``other``, since any other text may name host paths."""
    if isinstance(exc, (ModelLoadError, ImportError)):
        return f": {exc}"
    return other


class EngineRegistry:
    def __init__(self) -> None:
        # The pinned single engine; read it directly where a lease side effect is unwanted.
        self.engine: Engine | None = None
        # The id /v1/models shows for the single engine when its model_name is not a
        # useful name (a Hugging Face cache snapshot shows up as its revision hash).
        self.display_model_id: str | None = None
        self.model_manager: ModelPool | None = None
        # One lock per registry (shared across all models): starting model A blocks starting model B.
        self._start_lock: asyncio.Lock | None = None

    def set_engine(self, engine: Engine | None, display_id: str | None = None) -> None:
        """Set the single engine; ``display_id`` names it in /v1/models."""
        self.engine = engine
        self.display_model_id = display_id

    def get_engine(self) -> Engine | None:
        """The pinned single engine; records its first acquisition in a request."""
        from yunshu_engine.request_tracker import current_request_info

        engine = self.engine
        info: Any = current_request_info.get()
        if info is not None and engine is not None:
            info.model = self.display_model_id or getattr(engine, "model_name", None)
        marks = getattr(info, "latency_marks", None)
        if (
            marks is not None
            and engine is not None
            and getattr(engine, "is_loaded", False)
            and "model_lease" not in marks
        ):
            marks.setdefault("model_lease_start", time.perf_counter())
            marks["model_lease"] = time.perf_counter()
        return engine

    def generation(self) -> str:
        """Identity of the model instances currently serving requests.

        Changes whenever the single engine is replaced or a multi-model engine is loaded,
        unloaded or swapped, so caches keyed on it cannot outlive the model that made them.
        """
        parts = [f"e{id(self.engine)}"]
        if self.model_manager is not None:
            try:
                for entry in sorted(
                    self.model_manager.list_entries(), key=lambda e: e.model_id
                ):
                    parts.append(
                        f"{entry.model_id}:{entry.model_path}:{id(entry.engine)}:"
                        f"{entry.load_time}"
                    )
            except Exception:
                parts.append("m?")
        return "|".join(parts)

    def init_model_manager(
        self,
        max_memory_bytes: int | None = None,
        models_dir: str | None = None,
    ) -> ModelManager:
        """Build the model manager and auto-discover models from models_dir."""
        self.model_manager = ModelManager(max_memory_bytes=max_memory_bytes)
        if models_dir:
            _discover_models(self.model_manager, models_dir)
        return self.model_manager

    def engine_if_loaded(self, model_id: str | None) -> Engine | None:
        """The engine serving ``model_id`` without loading one: the loaded entry of a
        multi-model server, else the pinned engine."""
        manager = self.model_manager
        if manager is not None and model_id:
            entry = manager.get_entry(self.canonical_id(model_id))
            if entry is not None and entry.is_loaded and entry.engine is not None:
                return cast("Engine", entry.engine)
        return self.get_engine()

    def canonical_id(self, model_id: str) -> str:
        """The registered name a request's ``model`` means (aliases, case, provider prefix);
        the name as asked when the manager serves none."""
        manager = self.model_manager
        if manager is None or not model_id:
            return model_id
        return manager.resolve_model_id(model_id) or model_id

    def resolution_error(self, model_id: str, exc: BaseException) -> HTTPException:
        """Why :meth:`get_engine_for_model` failed: an unknown name is 404 (retrying will not
        help), a model that could not be loaded is 503. The exception's own text (local paths)
        stays in the server log; only a memory refusal's words are shown. A paused server and a
        load that waited for room in vain raise through to their own handlers, which keep ``Retry-After``."""
        if isinstance(exc, (ServingPausedError, MemoryBusyError)):
            raise exc
        logger.warning("model %s could not be loaded: %s", model_id, exc)
        manager = self.model_manager
        if manager is None or manager.resolve_model_id(model_id) is None:
            return HTTPException(404, f"Model '{model_id}' not found")
        if isinstance(exc, MemoryError):  # it never fits: no "try again"
            return HTTPException(507, f"Model '{model_id}' cannot be served: {exc}")
        return HTTPException(
            503, f"Model '{model_id}' failed to load{load_reason(exc)}"
        )

    async def get_engine_for_model(self, model_id: str) -> Engine:
        """Acquire/start a model and record the lease boundary for both serving modes."""
        from yunshu_engine.request_tracker import current_request_info

        info: Any = current_request_info.get()
        if info is not None:
            info.model = model_id
        marks = getattr(info, "latency_marks", {})
        marks.setdefault("model_lease_start", time.perf_counter())
        cold, started = self._is_cold(model_id), time.perf_counter()
        engine = await self._resolve_engine(model_id)
        marks["model_lease"] = time.perf_counter()
        if cold and info is not None:  # x_yunshu.load_ms, Ollama's load_duration
            info.load_ms = (marks["model_lease"] - started) * 1000.0
        return engine

    def _is_cold(self, model_id: str) -> bool:
        """Whether serving ``model_id`` has to load it first."""
        manager = self.model_manager
        if manager is not None:
            resolved = manager.resolve_model_id(model_id)
            entry = manager.get_entry(resolved) if resolved else None
            return entry is not None and not entry.is_loaded
        return self.engine is not None and not self.engine.is_running

    async def _resolve_engine(self, model_id: str) -> Engine:
        """Resolution order: the ModelManager (aliases, case, provider prefix), else the single engine."""
        manager = self.model_manager
        if manager is not None:
            resolved = manager.resolve_model_id(model_id)
            if resolved is None:
                raise KeyError(f"Model '{model_id}' not found in model manager")
            engine = await manager.get_engine(resolved)
            await self._ensure_started(engine)
            return engine

        # Single-engine fallback
        engine = self.engine
        if engine is not None and engine.resolve_model_id(model_id):
            if not engine.is_running:
                await engine.start()
            return engine

        raise KeyError(f"Model '{model_id}' not loaded")

    async def _ensure_started(self, engine: Engine) -> None:
        """Start an engine of any class once, even when several requests arrive for it together."""
        if not _needs_start(engine):
            return
        if self._start_lock is None:
            self._start_lock = asyncio.Lock()
        async with self._start_lock:
            # Double-check after acquiring the lock
            if _needs_start(engine) and hasattr(engine, "start"):
                await engine.start()


def _discover_models(manager: ModelManager, models_dir: str) -> None:
    """Scan a directory for model subdirectories and register them.

    Uses yunshu_engine.model_discovery for modality-aware detection
    (LLM, VLM, TTS, ASR, ImageGen) with estimated size calculation.
    Falls back to simple directory scan if model_discovery fails.
    """
    models_path = Path(models_dir)
    use_hf_cache = settings.get_bool("YUNSHU_HF_CACHE_MODELS")
    if not models_path.exists() and not use_hf_cache:
        return

    # Primary: use model_discovery module
    try:
        from yunshu_engine.model_discovery import (
            discover_hf_cache_models,
            discover_models,
        )

        discovered = discover_models(models_path) if models_path.exists() else {}
        if use_hf_cache:
            discovered = discover_hf_cache_models(discovered)
        for mid, info in discovered.items():
            manager.register_model(
                model_id=mid,
                model_path=info.model_path,
                estimated_bytes=info.estimated_size,
            )
        if discovered:
            logger.info(
                "Auto-discovered %d models from %s (via model_discovery)",
                len(discovered),
                models_path,
            )
        return
    except Exception:
        logger.debug(
            "model_discovery failed, falling back to simple scan", exc_info=True
        )

    # Fallback: simple directory scan
    if not models_path.exists():
        return
    for subdir in sorted(models_path.iterdir()):
        if not subdir.is_dir():
            continue

        has_config = (subdir / "config.json").exists()
        has_weights = any(subdir.glob("*.safetensors"))
        has_nested_weights = any(subdir.rglob("*.safetensors"))
        has_model_index = (subdir / "model_index.json").exists()
        if not (has_config or has_weights or has_nested_weights or has_model_index):
            continue

        model_id = subdir.name
        raw_bytes = sum(f.stat().st_size for f in subdir.rglob("*.safetensors"))
        # 1.8x to cover quantization overhead, KV cache, framework allocations
        estimated = int(raw_bytes * 1.8)

        manager.register_model(
            model_id=model_id,
            model_path=str(subdir),
            estimated_bytes=estimated,
        )


def _needs_start(engine: Engine) -> bool:
    if hasattr(engine, "is_loaded") and not engine.is_loaded:
        return True
    if hasattr(engine, "is_running"):
        running = engine.is_running
        return not (running() if callable(running) else running)
    return False
