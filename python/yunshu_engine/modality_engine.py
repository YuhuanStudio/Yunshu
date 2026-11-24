"""One lifecycle for the non-LLM engines (image, TTS, ASR, embeddings, scoring, OCR).

Each engine used to re-spell ``start`` / ``stop``: run the load on the MLX executor, drop the model
refs, ``gc.collect()``, ``sync_and_clear_cache`` on the executor. The copies drifted (the OCR engine
once forgot the release: a real 36 GB OOM; the embedding and scoring engines still did). Here the
sequence exists once; an engine implements only ``is_loaded``, ``_load_sync`` and ``_release``.

``Engine`` (LLM / VLM) keeps its own lifecycle (``engine_load.LoadMixin``) and is not a ModalityEngine.
"""

from __future__ import annotations

import asyncio
import gc
import logging

from .active_tracking import ActiveRequestMixin

logger = logging.getLogger(__name__)


class ModalityEngine(ActiveRequestMixin):
    """``start`` / ``stop`` / ``is_loaded`` / ``has_active_requests`` for a non-LLM engine.

    Subclasses implement:
      * ``is_loaded`` (property): True when the model is resident.
      * ``_load_sync()``: load the weights; runs on the MLX executor thread.
      * ``_release()``: drop every reference that keeps GPU memory alive (weights, processors,
        caches built from them). Must be safe to call on a partially loaded engine.
    ``_load_async`` / ``_release_async`` default to the two sync hooks on the executor / the loop;
    an engine that owns another async resource (OCR owns an ``Engine``) overrides them.
    """

    def __init__(self, model_path: str) -> None:
        from .mlx_executor import get_mlx_executor

        self._model_path = model_path
        self._running = False
        self._executor = get_mlx_executor()

    @property
    def model_name(self) -> str:
        return self._model_path.rstrip("/").rsplit("/", 1)[-1]

    @property
    def is_loaded(self) -> bool:
        raise NotImplementedError

    def _load_sync(self) -> None:
        raise NotImplementedError

    def _release(self) -> None:
        raise NotImplementedError

    async def _load_async(self) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._load_sync)

    async def _release_async(self) -> None:
        self._release()

    async def start(self) -> None:
        """Load the model (idempotent). A failed load releases whatever it had built."""
        if self.is_loaded:
            self._running = True
            return
        try:
            await self._load_async()
        except BaseException:
            self._running = False
            await self._unload()
            raise
        self._running = True

    async def stop(self) -> None:
        """Release the model and hand the Metal buffer pool back (idempotent)."""
        if not self._running and not self.is_loaded:
            return
        self._running = False
        await self._unload()

    async def _unload(self) -> None:
        await self._release_async()
        gc.collect()
        from .mlx_executor import sync_and_clear_cache

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, sync_and_clear_cache)
