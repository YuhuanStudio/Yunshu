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
import threading

from . import settings
from .active_tracking import ActiveRequestMixin
from .aux_executor import (
    Placement,
    executor_for,
    log_placement,
    parse_placement,
    resolve,
)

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

    #: a forward-only / denoiser model keeps no KV next to its weights (OCREngine, which wraps a VLM, overrides)
    needs_kv: bool = False

    #: the placement key of this engine (one of ``aux_executor.MODALITIES``); "" = not placeable, always GPU
    modality: str = ""
    #: the devices this engine has a backend for. ``gpu`` (MLX) always; add ``ane`` / ``cpu`` only for a
    #: backend that is not MLX (Vision, Core ML, Accelerate): MLX never runs on a second thread.
    supported_devices: tuple[str, ...] = ("gpu",)

    def __init__(self, model_path: str) -> None:
        self._model_path = model_path
        self._running = False
        requested = parse_placement(settings.get("YUNSHU_AUX_PLACEMENT"))
        self.placement: Placement = resolve(
            self.modality, self.supported_devices, requested if self.modality else {}
        )
        if self.modality:
            log_placement(self.placement)
        self._executor = executor_for(self.placement.device)

    @property
    def is_running(self) -> bool:
        """Whether ``start`` ran and ``stop`` has not."""
        return bool(self._running)

    @property
    def is_embedding_only(self) -> bool:
        """Whether this checkpoint only serves embeddings (read once from its files)."""
        cached = self.__dict__.get("_embedding_only")
        if not isinstance(cached, bool):
            from .checkpoint_kind import is_embedding_checkpoint

            cached = self._embedding_only = is_embedding_checkpoint(self._model_path)
        return cached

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

    def _release_idle(self) -> int:
        """What this engine keeps only for its next request (a lazily built adapter, a pool), dropped when the process goes
        idle; returns the bytes let go. Runs on the MLX thread inside the idle trim. Default: nothing beyond the weights."""
        return 0

    @property
    def _idle_owner(self) -> str:
        return f"{type(self).__name__}:{self.model_name}:{id(self):x}"

    def _fetch_sync(self) -> None:
        """Files the load needs from the network. Runs before ``_load_sync``, on a plain thread: a download on the
        MLX thread would hold up every other model."""

    async def _load_async(self) -> None:
        from .memory_ledger import run_load

        await asyncio.to_thread(self._fetch_sync)

        await run_load(
            self._executor, self._load_sync, on_mlx=self.placement.device == "gpu"
        )

    async def _release_async(self) -> None:
        self._release()

    async def _run_cancellable(self, make_sync, cancel_event=None):
        """Run a sync closure on the executor so it can be abandoned: the one cancel contract of the
        non-LLM engines. ``make_sync(cancel_flag)`` returns the 0-arg callable to run; the callable polls
        ``cancel_flag.is_set()`` at its own quantum (a diffusion step, a TTS chunk) and raises
        ``asyncio.CancelledError`` to stop. The flag is set when ``cancel_event`` (a client disconnect) is
        set, early or late, and when the awaiting task itself is cancelled (executor work cannot be killed by
        ``task.cancel``; a closure still queued behind other work is dropped before it starts)."""
        _cancel = threading.Event()
        if cancel_event is not None and cancel_event.is_set():
            _cancel.set()

        async def _watch():
            while not _cancel.is_set():
                if cancel_event.is_set():
                    _cancel.set()
                    return
                await asyncio.sleep(0.02)

        loop = asyncio.get_running_loop()
        watcher = loop.create_task(_watch()) if cancel_event is not None else None
        try:
            return await loop.run_in_executor(self._executor, make_sync(_cancel))
        except asyncio.CancelledError:
            _cancel.set()
            raise
        finally:
            if watcher is not None:
                watcher.cancel()

    async def start(self) -> None:
        """Load the model (idempotent). A failed load releases whatever it had built."""
        if self.is_loaded:
            self._running = True
            self._register_idle()
            return
        try:
            await self._load_async()
        except BaseException:
            self._running = False
            await self._unload()
            raise
        self._running = True
        self._register_idle()

    def _register_idle(self) -> None:
        from .memory_ledger import get_ledger

        get_ledger().register_idle_releaser(self._idle_owner, self._release_idle)

    async def stop(self) -> None:
        """Release the model and hand the Metal buffer pool back (idempotent)."""
        if not self._running and not self.is_loaded:
            return
        self._running = False
        await self._unload()

    async def _unload(self) -> None:
        from .memory_ledger import get_ledger

        get_ledger().unregister_idle_releaser(self._idle_owner)
        await self._release_async()
        gc.collect()
        from .mlx_executor import get_mlx_executor, sync_and_clear_cache

        loop = asyncio.get_running_loop()
        # The cache clear is MLX work: always the MLX thread, whatever device the engine's own work runs on.
        await loop.run_in_executor(get_mlx_executor(), sync_and_clear_cache)
