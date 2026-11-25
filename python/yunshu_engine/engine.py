# Upstream (inspired): vllm-project/vllm (Apache-2.0) vllm/reasoning/qwen3_reasoning_parser.py @ 22a58640b
#   (a <tool_call> token ends unclosed reasoning; see vendor.json)
from __future__ import annotations

"""Yunshu VLM Engine — Vision-Language Model inference.

Two-tier model loading:
- mlx-lm for text-only LLMs (qwen3, llama, gemma, etc.)
- mlx-vlm model classes for VLM/Omni models (qwen3_omni_moe, qwen3_vl, etc.)

Generation uses mlx-lm primitives (make_sampler, generate_step) for text-only.
For VLM models with vision features, uses model.language_model directly
with mlx-vlm's cache management.

Architecture:
- Unified load via mlx_lm.utils.load_model() with get_model_classes fallback
- Text generation: mlx_lm.generate.generate_step (1D input_ids)
- VLM text-only: model.language_model + manual generate loop
- Vision features: model.get_input_embeddings() (from mlx-vlm reference)
- Vision feature caching: skip re-encoding when same image seen again
- KV prefix reuse: skip prefix prefill for same image across conversations
- GPU work serialized on shared executor (mlx_executor pattern)
- Streaming via tokenizer.detokenizer (per-request, never pooled)
"""

import array
import asyncio
import base64
import collections
import concurrent.futures
import contextlib
import contextvars
import functools
import gc
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from . import (
    answer_now,
    engagement,
    fallbacks,
    gc_policy,
    netguard,
    next_turn,
    settings,
)
from .arch import registry
from .engine_load import LoadMixin
from .memory_admission import (
    APC_FLUSH_KV_FACTOR,
    MemoryAdmissionError,
    memory_limit_error,
    metal_oom_refusal,
    refusal_text,
)
from .paths import confine_local_media, private_media_dir
from .request import RequestOutput
from .special_tokens import neutralize_special_text
from .types import EngineConfig
from .video_input import FrameGroup, LoadedVideo, load_video_file

logger = logging.getLogger(__name__)
_DISPOSALS: set[asyncio.Future] = (
    set()
)  # releases of cancelled starts still in flight (strong refs)


# Per-request temp-file registry. Set to a fresh list at the start of each
# generate()/generate_stream() call so cleanup deletes EXACTLY the files THIS request
# created — identity-based, not the old positional `_temp_files[offset:]` slice that
# raced (offset captured before the extraction `await`s, so two concurrent requests —
# or a single n>1 request via asyncio.gather — captured the same offset and one deleted
# the other's images mid-inference). ContextVars copy-on-task-create, so sibling tasks
# stay isolated. Registration still mirrors into the engine's global list for stop() sweep.
_request_temp_files: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "vlm_request_temp_files", default=None
)


class _RunnerCall(functools.partial):
    """A runner request prepared on the MLX thread, to be consumed off it.

    The batch runner's driver needs the (single) MLX executor, so the request
    must wait for its tokens on another thread; ``_generate_sync`` /
    ``_stream_sync`` return this instead of generating inline.
    """


async def _resolve_media_target(url: str):
    """SSRF protection for remote media: one shared network policy (see ``netguard``) resolves
    the host off the event loop and refuses private, loopback, link-local, CGNAT, multicast,
    reserved and IPv4-mapped IPv6 addresses. Raises ValueError("SSRF blocked: ...")."""
    from .netguard import UrlNotAllowedError, resolve_target

    try:
        return await resolve_target(url, allow_private=False)
    except UrlNotAllowedError as e:
        raise ValueError(f"SSRF blocked: {e}") from e


def _completion_count(stats) -> int:
    """Tokens the reply consumed: the consumer's count, else the runner's progress."""
    return max(
        0,
        int(getattr(stats, "consumed", 0) or stats.generated)
        - int(getattr(stats, "stop_dropped_tokens", 0) or 0),
    )


def note_missing_mtp_head(problem: str | None) -> None:
    """A speculative family whose checkpoint has no usable MTP head (and no DFlash drafter) decodes plain: logged and
    counted as the fallback ``mtp_head_missing`` (EN-135), never silent."""
    if problem is None:
        return
    logger.warning(
        "Checkpoint has no detectable MTP head (and no DFlash drafter): %s", problem
    )
    fallbacks.record("mtp_head_missing", problem)


_UNSET: Any = object()  # "argument not given" (None is a real value for an orphan key)


class _ThreadSafeQueue:
    """Wraps asyncio.Queue for the MLX/consumer threads.

    ``put_blocking`` bounds data by the async consumer. ``put_nowait`` carries the terminal
    items (end sentinel, error): it never drops one when the queue is full, it parks it
    behind the data and delivers it, in order, as soon as the consumer makes room.
    """

    def __init__(self, async_q, ev_loop):
        self._q = async_q
        self._loop = ev_loop
        self._backlog: collections.deque = collections.deque()
        self._drain: asyncio.Future | None = None
        self._closed = False

    def close(self):  # event-loop thread
        """The consumer is gone: drop parked terminal items and stop the drain task, which
        would otherwise wait forever on a queue nobody reads."""
        self._closed = True
        self._backlog.clear()
        if self._drain is not None and not self._drain.done():
            self._drain.cancel()

    def put_nowait(self, item):
        with contextlib.suppress(RuntimeError):  # event loop closed during shutdown
            self._loop.call_soon_threadsafe(self._put_terminal, item)

    def _put_terminal(self, item):  # event-loop thread
        if self._closed:
            return
        if self._backlog or self._q.full():
            self._backlog.append(item)
            if self._drain is None or self._drain.done():
                self._drain = asyncio.ensure_future(self._drain_backlog())
        else:
            self._q.put_nowait(item)

    async def _drain_backlog(self):
        while self._backlog:
            await self._q.put(self._backlog[0])
            if self._backlog:
                self._backlog.popleft()

    def put_blocking(self, item, cancel):
        """Bound the runner's producer by the async consumer, including slow clients."""
        try:
            future = asyncio.run_coroutine_threadsafe(self._q.put(item), self._loop)
        except RuntimeError:
            return False
        while True:
            try:
                future.result(timeout=0.05)
                return True
            except TimeoutError:
                if cancel is not None and cancel.is_set():
                    future.cancel()
                    return False
            except Exception:
                return False


class _VLMTextPromptCache:
    """Thread-safe LRU cache for VLM text prompt tokenization results.

    Caches the output of _format_prompt() + tokenizer.encode() keyed by a
    content hash of the input messages.  On cache hit, the expensive
    tokenization step is skipped entirely.

    Also caches the output of _processor.apply_chat_template() for the VLM
    vision path (VLM models with images/audio), keyed by messages + template
    kwargs hash.

    Memory-bounded with LRU eviction by entry count AND total size (a few long agent
    prompts must not pin hundreds of MB): token ids are kept as a compact int32 array
    (4 bytes a token, a Python list costs about 36), and the cache holds at most
    ``max_total_tokens`` tokens / ``max_total_chars`` template characters.
    Thread-safe via internal lock.
    """

    def __init__(
        self,
        max_entries: int = 256,
        max_total_tokens: int = 4_000_000,
        max_total_chars: int = 16_000_000,
    ) -> None:
        from collections import OrderedDict

        self._cache: OrderedDict[str, array.array] = OrderedDict()
        self._template_cache: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._max_total_tokens = max_total_tokens
        self._max_total_chars = max_total_chars
        self._total_tokens = 0
        self._total_chars = 0
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}
        from .tokenizer_prefix import TokenizerPrefixCache

        self.prefix_tokens = TokenizerPrefixCache()

    @staticmethod
    def _compute_messages_hash(
        messages: list[dict], enable_thinking: bool | None = None
    ) -> str:
        """Stable hash of message content for cache keying."""
        import hashlib
        import json

        h = hashlib.blake2b(digest_size=16)
        h.update(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode())
        if enable_thinking is not None:
            h.update(str(enable_thinking).encode())
        return h.hexdigest()

    def get_token_ids(self, cache_key: str) -> list[int] | None:
        """Look up cached token IDs for a prompt."""
        with self._lock:
            entry = self._cache.get(cache_key)
            if entry is not None:
                self._cache.move_to_end(cache_key)
                self._stats["hits"] += 1
                return entry.tolist()
            self._stats["misses"] += 1
            return None

    def put_token_ids(self, cache_key: str, token_ids: list[int]) -> None:
        """Store token IDs for a prompt."""
        if len(token_ids) > self._max_total_tokens:
            return  # one prompt larger than the whole budget is not worth keeping
        packed = array.array("i", token_ids)
        with self._lock:
            old = self._cache.pop(cache_key, None)
            if old is not None:
                self._total_tokens -= len(old)
            while self._cache and (
                len(self._cache) >= self._max_entries
                or self._total_tokens + len(packed) > self._max_total_tokens
            ):
                _, evicted = self._cache.popitem(last=False)
                self._total_tokens -= len(evicted)
                self._stats["evictions"] += 1
            self._cache[cache_key] = packed
            self._total_tokens += len(packed)

    def get_template_text(self, cache_key: str) -> str | None:
        """Look up cached chat template text for VLM vision path."""
        with self._lock:
            entry = self._template_cache.get(cache_key)
            if entry is not None:
                self._template_cache.move_to_end(cache_key)
                self._stats["hits"] += 1
                return entry
            self._stats["misses"] += 1
            return None

    def put_template_text(self, cache_key: str, template_text: str) -> None:
        """Store chat template text for VLM vision path."""
        if len(template_text) > self._max_total_chars:
            return
        with self._lock:
            old = self._template_cache.pop(cache_key, None)
            if old is not None:
                self._total_chars -= len(old)
            while self._template_cache and (
                len(self._template_cache) >= self._max_entries
                or self._total_chars + len(template_text) > self._max_total_chars
            ):
                _, evicted = self._template_cache.popitem(last=False)
                self._total_chars -= len(evicted)
                self._stats["evictions"] += 1
            self._template_cache[cache_key] = template_text
            self._total_chars += len(template_text)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._template_cache.clear()
            self._total_tokens = self._total_chars = 0
        self.prefix_tokens.clear()

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            s = dict(self._stats)
            s["tokenization_entries"] = len(self._cache)
            s["template_entries"] = len(self._template_cache)
            s["max_entries"] = self._max_entries
            s["cached_tokens"] = self._total_tokens
            s["template_chars"] = self._total_chars
            return s


def apc_prefill_stride(
    spec_family: bool,
    invariant: bool,
    own_prefill_grid: bool,
    step: int,
    generic: bool = False,
) -> int:
    """APC checkpoint grid: checkpoints sit only where a cold run of the same request also ends a forward.

    Invariant kernels (Qwen3.5) make that hold at any split. A family with its own packed forward whose
    prefill is not split-invariant (a ``LoadHooks.own_forward`` arch) needs the grid: with stride 0 a turn-2 hit restored at the
    turn-1 prompt end, the tail was prefilled as one span the cold run never had, and logprobs
    drifted (|dlp| 0.05 at 32K; tokens equal). The generic layer (the model's own stock forward) is no more
    split-invariant than such a family, so it takes the same grid."""
    grid = generic or (spec_family and (invariant or own_prefill_grid))
    if grid:
        from . import engagement

        engagement.count("prefill_stride_rule")
    return step if grid else 0


def _log_stream_failure(exc: BaseException, req_id: str, prompt_tokens: int) -> None:
    """An admission refusal is the expected 400/507 answer: one WARNING line, no traceback."""
    if isinstance(exc, MemoryAdmissionError):
        logger.warning(
            "request %s refused by memory admission: prompt_tokens=%d fits_tokens=%s",
            req_id,
            prompt_tokens,
            getattr(exc, "fits_tokens", None),
        )
        return
    logger.error("batch runner streaming error: %s", exc, exc_info=True)


def generic_draft_mode(drafters, ngram_default: bool) -> str | None:
    """The row drafter a generic-layer runner draws from, named as its engaged log line reports it (None: no drafting)."""
    head = getattr(drafters, "head", None)
    for name, obj in (
        ("assistant", getattr(drafters, "assistant", None)),
        ("draftlm", getattr(drafters, "draft_lm", None)),
        (getattr(head, "label", "head"), head),
    ):
        if obj is not None:
            return name
    return "ngram" if ngram_default else None


def _prefill_step(traits: Any, default: int) -> int:
    """The prefill step a family's Traits set through a setting; ``default`` when it declares none."""
    name = traits.prefill_step_setting
    return int(settings.get(name)) if name else default


def _max_draft(traits: Any, block: int | None) -> int | None:
    """Drafts per round for a family whose Traits set a block offset; None when it sets none."""
    off = traits.draft_block_offset
    return None if off is None else max(0, int(block or 2) - off)


def _round_prefill_chunk() -> int:
    """Prompt tokens per round-driver prefill atom (one definition: round_driver/driver.py CHUNK).
    A decoding row only steps between prefill forwards, so small atoms keep it running beside a
    long prompt (Qwen3.8-27B, M5 Max: 512 -> 6 tok/s, 128 -> 24 tok/s for one MTP row beside an
    8K prompt). The atom grid is fixed per prompt, so output never depends on what else runs."""
    from .round_driver.driver import CHUNK

    return CHUNK


def clamp_to_context(model: Any, prompt_tokens: int, max_tokens: int) -> int:
    """Refuse a prompt that fills the model's context window and cut ``max_tokens`` to what is left, so a
    reply never decodes past ``max_position_embeddings`` into RoPE-extrapolated garbage (the text fast
    path's rule). A model with no declared window (or none loaded) is unclamped."""
    from .context_budget import reject_overlong_prompt
    from .engine_policy import _resolve_model_max_ctx

    if model is None:
        return max_tokens
    max_ctx = _resolve_model_max_ctx(model.language_model)
    if max_ctx <= 0:
        return max_tokens
    reject_overlong_prompt(prompt_tokens, max_ctx)
    room = max_ctx - prompt_tokens
    if max_tokens > room:
        logger.info(
            "Clamped max_tokens %d -> %d to fit the context (prompt=%d, ctx=%d)",
            max_tokens,
            room,
            prompt_tokens,
            max_ctx,
        )
        return room
    return max_tokens


class Engine(LoadMixin):
    """Multimodal (mlx-vlm) model engine.

    Every request is served by ``BatchRunner``, which hosts the round driver
    (``round_driver/``): each request prefills on its own cache, then joins a
    shared decode batch with APC prefix reuse and — for Qwen3.5-family
    checkpoints — MTP/DFlash speculative decoding. Text-only mlx-lm
    models are served here too (``text_mode``, what model_manager builds for every text-only checkpoint); a
    checkpoint the driver cannot load is refused (``textlm.text_driver_blockers``).
    The pre-runner generation loops are recorded in
    docs/archive/legacy_vlm_loop/README.md.
    """

    _text_mode: bool = (
        False  # set per instance by __init__; a bare instance is a vision engine
    )

    def __init__(
        self,
        model_path: str,
        config: EngineConfig | None = None,
        text_mode: bool = False,
    ) -> None:
        self._model_path = model_path
        # a text-only mlx-lm checkpoint served on the generic layer (the round driver)
        self._text_mode = text_mode
        self._text_kv_precision = "bf16"
        self._model: Any = None
        self._tokenizer = None
        self._apc_backend: Any = None
        self._apc_plan_manager: Any = (
            None  # cache off: the same checkpoint plan, nothing stored
        )
        self._apc_semantic_hash = None
        self._batch_runner = None
        self._processor = None
        self._config: dict = {}
        self._running = False
        self._active_count = 0
        self._rehearsal_cancel: threading.Event | None = None
        self._rehearsal_state: next_turn.RehearsalState | None = None
        self._rehearsal_task: asyncio.Future | None = None
        self._active_count_lock = threading.Lock()
        self._lease_holders: dict[
            int, tuple[str, float]
        ] = {}  # token -> (what, taken at): who holds _active_count
        self._lease_seq = 0
        self._num_requests_processed = 0
        self._total_reasoning_tokens = 0
        self._start_time = 0.0
        self._has_vision = False
        self._is_vlm = False
        self._temp_files: list[str] | None = None
        self._temp_files_lock = threading.Lock()

        from yunshu_engine.tokens import TokenCountCache

        self._guard_token_counts = TokenCountCache()

        # Text prompt tokenization cache — caches _format_prompt() output and
        # tokenizer.encode() results keyed by message content hash (and the
        # template extras), plus _processor.apply_chat_template() output for
        # media prompts. Avoids re-templating identical prompts.
        self._text_prompt_cache = _VLMTextPromptCache(
            max_entries=256,
        )
        # Memoized backbone serving capabilities (see model_backend.py).
        self._backend_caps: Any = None
        self._mx_large_model = False

        from .kernels.scope import ScopedExecutor
        from .mlx_executor import get_mlx_executor

        self._executor = ScopedExecutor(
            get_mlx_executor(),
            lambda: getattr(self.__dict__.get("_hooks"), "family", None),
        )

        # MultimodalPipelineCoordinator — unified 7-stage pipeline
        from .staged_pipeline import (
            MultimodalPipelineCoordinator,
        )

        self._pipeline = MultimodalPipelineCoordinator()
        self._register_pipeline_processors()

    @property
    def model_name(self) -> str:
        return (
            self._model_path.rsplit("/", 1)[-1]
            if "/" in self._model_path
            else self._model_path
        )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_running(self) -> bool:
        return self._running

    def has_active_requests(self) -> bool:
        return self._active_count > 0

    @property
    def has_vision(self) -> bool:
        return self._has_vision

    def _register_pipeline_processors(self) -> None:
        """Register VLM-specific processors into MultimodalPipelineCoordinator."""
        from .staged_pipeline import PipelineStage

        def _text_preprocess(inputs, config):
            data = inputs.get("request") if isinstance(inputs, dict) else inputs
            if data is None:
                return inputs
            messages = data.params.get("messages", [])
            text = data.text
            if not text and messages:
                for msg in reversed(messages):
                    content = msg.get("content", "")
                    if isinstance(content, str) and content.strip():
                        text = content
                        break
            return {"text": text, "messages": messages}

        def _image_preprocess(inputs, config):
            data = inputs.get("request") if isinstance(inputs, dict) else inputs
            if data is None or not data.images:
                return None
            return {"image_paths": data.images}

        def _audio_preprocess(inputs, config):
            data = inputs.get("request") if isinstance(inputs, dict) else inputs
            if data is None or not data.audio:
                return None
            return {"audio_paths": data.audio}

        self._pipeline.register_processor(
            PipelineStage.TEXT_PREPROCESS,
            "text",
            _text_preprocess,
        )
        self._pipeline.register_processor(
            PipelineStage.IMAGE_PREPROCESS,
            "image",
            _image_preprocess,
        )
        self._pipeline.register_processor(
            PipelineStage.AUDIO_PREPROCESS,
            "audio",
            _audio_preprocess,
        )

    _estream_resident = 0.0  # resident share of routed experts for this load (0: all resident), set by load()

    async def start(self) -> None:
        if self._model is not None:
            self._running = True
            self._start_time = time.monotonic()
            return
        # Always load on the MLX executor thread — required for mlx-vlm models
        # whose weights must share the same GPU stream as compute
        loop = asyncio.get_running_loop()
        load = loop.run_in_executor(
            self._executor,  # type: ignore[arg-type]  # ScopedExecutor
            self.load,
        )
        try:
            await load
        except BaseException as exc:
            # load() failed or the start was cancelled: do NOT set _running=True, and release what the load built
            # (patches, tables, the model) so nothing outlives the engine nobody holds. A cancelled start leaves
            # the load thread running; it is released once that thread ends.
            self._running = False
            if isinstance(exc, Exception):
                await self._dispose_failed_start()
            else:
                task = asyncio.ensure_future(
                    self._dispose_failed_start(after_load=True)
                )
                _DISPOSALS.add(task)
                task.add_done_callback(_DISPOSALS.discard)
            raise
        self._running = True
        self._start_time = time.monotonic()
        await self._warm_prompt_prefill()

    async def _dispose_failed_start(self, after_load: bool = False) -> None:
        """Stop the engine a failed or cancelled ``start`` left half built. ``after_load``: the load thread may
        still run (the start was cancelled); a no-op queued on the single MLX executor returns once it has ended."""
        if after_load:
            with contextlib.suppress(BaseException):
                await asyncio.get_running_loop().run_in_executor(
                    self._executor,  # type: ignore[arg-type]  # ScopedExecutor
                    lambda: None,
                )
        try:
            await self.stop()
        except Exception:  # noqa: BLE001 - the start's own error is the one the caller sees
            logger.warning(
                "releasing the failed start of %s", self._model_path, exc_info=True
            )

    def _warm_prompt_ids(self) -> list[list[int]]:
        """Token ids of every ``YUNSHU_WARM_PROMPTS`` entry; empty without a prefix cache to fill."""
        if self._apc_backend is None or self._tokenizer is None:
            return []
        from .warm_prompts import resolve_warm_prompts

        out = []
        for text in resolve_warm_prompts():
            ids = self._tokenizer.encode(text, add_special_tokens=False)
            if ids:
                out.append([int(i) for i in ids])
        return out

    async def _warm_prompt_prefill(self) -> None:
        """Prefill ``YUNSHU_WARM_PROMPTS`` into the prefix cache at startup (one greedy token each), so the first
        request that starts with one of them hits it. A failure costs only that warm-up, never the start."""
        prompts = self._warm_prompt_ids()
        if not prompts:
            return
        loop = asyncio.get_running_loop()
        for ids in prompts:
            params = self._runner_kwargs(
                max_tokens=1,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                seed=None,
                stop=None,
                stop_token_ids=[],
                repetition_penalty=1.0,
                logprobs=False,
                top_logprobs=None,
                enable_thinking=None,
                thinking_budget=None,
                cancel_event=threading.Event(),
                kwargs={},
            )
            call = _RunnerCall(
                self._generate_vlm_runner_text,
                ids,
                extras={},
                prompt_kwargs=None,
                apc_semantic_hash=None,
                prompt_cache_plan=None,
                **params,
            )
            try:
                await loop.run_in_executor(self._runner_consumers(), call)
                logger.info("Warm prompt prefilled: %d tokens", len(ids))
            except Exception:
                logger.warning("Warm prompt prefill failed", exc_info=True)

    async def stop(self) -> None:
        """Stop and release resources.

        Idempotent: safe to call multiple times.
        """
        if not self._running and self._model is None:
            return
        # Wait for active requests to complete before releasing model
        # to prevent use-after-free on _model during in-flight inference.
        import time as _time_mod

        deadline = _time_mod.monotonic() + 10.0
        while self.has_active_requests() and _time_mod.monotonic() < deadline:
            await asyncio.sleep(0.1)
        if self.has_active_requests():
            logger.warning("VLM stop(): active requests still pending after 10s wait")
        arenas = getattr(self, "_estream_arenas", None)
        if arenas:
            from . import expert_stream

            st = expert_stream.stats(arenas)
            logger.info(
                "expert streaming: session hit rate %s (%d hits, %d misses), %.1f GiB read, %d slots, seconds %s",
                None if st["hit_rate"] is None else round(st["hit_rate"], 4),
                st["hits"],
                st["misses"],
                st["bytes_read"] / (1 << 30),
                sum(a.slots for a in arenas),
                {k: round(v, 2) for k, v in st["time_s"].items()},
            )
            try:
                saved = expert_stream.save_profile(arenas, self._model_path)
                if saved is not None:
                    logger.info("expert streaming: routing profile updated: %s", saved)
            except OSError:
                logger.warning(
                    "expert streaming: routing profile not saved", exc_info=True
                )
        self._cleanup_temp_files()
        apc = self._apc_backend
        if apc is not None:
            # Persist resident checkpoints to the SSD tier (if any) before dropping them. close() decodes and
            # evaluates cache arrays, so it runs on the MLX thread like every other array work.
            try:
                await asyncio.get_running_loop().run_in_executor(
                    self._executor,  # type: ignore[arg-type]  # ScopedExecutor
                    apc.close,
                )
            except Exception:  # noqa: BLE001
                logger.warning(
                    "APC close failed: SSD checkpoints not saved", exc_info=True
                )
        self._family_hooks().forget(self._model)
        arenas = getattr(self, "_estream_arenas", None)
        if arenas:  # streamed experts: close the files, drop the arenas (their device memory) with this model
            from . import expert_stream

            expert_stream.release(arenas)
        self._estream_arenas = None
        runner = self._batch_runner
        if runner is not None:
            runner.close()
        self._hooks = None
        self._model = None
        self._tokenizer = None
        self._apc_backend = None
        self._apc_plan_manager = None
        self._apc_semantic_hash = None
        self._batch_runner = None
        self._processor = None
        self._running = False
        if getattr(self, "_gc_policy", "default") != "default":
            gc_policy.unfreeze()
            self._gc_policy = "default"

        self._text_prompt_cache.clear()
        guard_counts = getattr(self, "_guard_token_counts", None)
        if guard_counts is not None:
            guard_counts.clear()
        self._backend_caps = None

        gc.collect()
        loop = asyncio.get_running_loop()
        from .mlx_executor import sync_and_clear_cache

        await loop.run_in_executor(
            self._executor,  # type: ignore[arg-type]  # ScopedExecutor, not a concurrent.futures.Executor subclass
            sync_and_clear_cache,
        )

    def resolve_model_id(self, model_id: str) -> bool:
        return model_id in {
            self.model_name,
            self._model_path,
            self.model_name.lower(),
            self._model_path.lower(),
        }

    # ── Generation ──

    def _apc_capacity_allows(self, input_ids) -> bool:
        from . import fallbacks

        ok = self._apc_capacity_fits(input_ids)
        if not ok:
            fallbacks.record(
                "apc_capacity_chunked",
                "prompt exceeds the APC RAM budget; chunked prefill",
            )
        return ok

    def _apc_capacity_fits(self, input_ids) -> bool:
        """Avoid costly chunked prefill when this Qwen cache cannot be retained.

        Calibrated from 8K/32K/64K checkpoint resident-byte probes. Keep a
        matching existing checkpoint eligible even when the full new prompt
        exceeds budget: partial prefix reuse can still save prefill time.
        """
        manager = self._apc_backend
        if input_ids is None or manager is None:
            return True
        calibration = registry.apc_capacity(self._config)
        if calibration is None:
            return True
        budget = getattr(manager, "memory_max_bytes", None)
        if budget is None or getattr(manager, "disk", None) is not None:
            # A checkpoint too big for RAM still lands on the SSD tier when there is one.
            return True
        # The family's declared resident size (arch APC_CAPACITY). Its margin covers short history growth
        # and prevents a nominal fit from paying chunk overhead but not storing.
        estimated = (
            calibration.fixed_bytes + len(input_ids) * calibration.per_token_bytes
        )
        if estimated * calibration.margin <= budget:
            return True
        try:
            tokens = tuple(input_ids.tolist())
            with manager.lock:
                return any(
                    entry.extra_hash == self._apc_semantic_hash
                    and len(entry.token_ids) >= 512
                    and len(entry.token_ids) < len(tokens)
                    and tokens[: len(entry.token_ids)] == entry.token_ids
                    for entry in manager._exact_cache.values()
                )
        except Exception:
            logger.debug("APC capacity prefix check unavailable", exc_info=True)
            return False

    def _take_active_lease(self, kind: str) -> int:
        from .request_tracker import current_request_id

        with self._active_count_lock:
            self._active_count += 1
            self._lease_seq += 1
            self._lease_holders[self._lease_seq] = (
                f"{kind} {current_request_id.get() or '-'}",
                time.monotonic(),
            )
            return self._lease_seq

    async def run_on_mlx(self, fn, *args):
        """Run ``fn(*args)`` on the MLX thread holding this engine's idle gate (see ``run_leased``): the way
        the gateway does pooling / cache work on a served model without racing an unload."""
        from .mlx_executor import run_leased

        return await run_leased(
            lambda: self._take_active_lease("mlx"),
            lambda token: self._release_active_lease(token=token),
            fn,
            *args,
        )

    def active_lease_holders(self) -> list[str]:
        """The requests holding the idle gate (what, seconds held), oldest first."""
        now = time.monotonic()
        with self._active_count_lock:
            return [f"{w} {now - t:.1f}s" for w, t in self._lease_holders.values()]

    def _release_active_lease(self, _future=None, token: int | None = None) -> None:
        if _future is not None and not _future.cancelled():
            _future.exception()  # mark a worker failure retrieved (the request already timed out)
        with self._active_count_lock:
            self._active_count = max(0, self._active_count - 1)
            self._lease_holders.pop(token, None) if token else None

    async def generate(
        self,
        prompt: list[dict] | None = None,
        messages: list[dict] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        seed: int | None = None,
        repetition_penalty: float = 1.0,
        stop: list[str] | None = None,
        enable_thinking: bool | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        priority: int = 0,
        **kwargs,
    ) -> dict[str, Any]:
        """Non-streaming generation. Supports image input for VLM models."""
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        elif prompt is not None:
            messages = prompt
        else:
            messages = messages or []
        if self._model is None:
            raise RuntimeError("Engine not started")
        _params = dict(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            repetition_penalty=repetition_penalty,
            stop=stop,
            enable_thinking=enable_thinking,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            **kwargs,
        )
        # one generation core: the reply is the fold of the stream (a retry that arrives non-streaming can adopt a
        # streamed orphan and the reverse, instead of recomputing it)
        return await self._generate_collect(
            messages, _params, self._orphan_key(messages, _params)
        )

    async def _generate_collect(
        self, messages, params: dict, key: Any = _UNSET
    ) -> dict[str, Any]:
        """Non-streaming result assembled from the streaming core (same shape as the
        direct path: reasoning wrapped in think tags, exact counts)."""
        parts: list[str] = []
        reasoning: list[str] = []
        lps: list[Any] = []
        thinking = generated = cached = prompt_tokens = 0
        finish = None
        stop_seq = False
        matched: str | None = None
        prompt_scores = None
        timed_out = {
            "text": "",
            "finish_reason": "timeout",
            "model": self.model_name,
            "created": int(time.time()),
            "reasoning_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        # A non-streaming ``timeout`` bounds the whole call (the streaming core reads the same
        # field as a gap between tokens): the deadline below ends a reply that keeps arriving.
        deadline = asyncio.timeout(params.get("timeout_seconds") or None)
        try:
            async with (
                deadline,
                contextlib.aclosing(  # type: ignore[type-var]  # an async generator at runtime
                    self.generate_stream(messages=messages, orphan_key=key, **params)
                ) as stream,
            ):
                async for out in stream:
                    if out.error:
                        if str(out.error).startswith("Streaming timeout"):
                            return timed_out
                        refusal = memory_limit_error(str(out.error))
                        if refusal is not None:
                            raise refusal
                        raise RuntimeError(out.error)
                    if out.new_text:
                        (
                            reasoning if out.current_state == "reasoning" else parts
                        ).append(out.new_text)
                    if out.prompt_logprobs is not None:
                        prompt_scores = out.prompt_logprobs
                    if out.logprobs:
                        lps.extend(out.logprobs)
                    thinking = max(thinking, out.reasoning_tokens or 0)
                    generated = max(generated, out.completion_tokens or 0)
                    prompt_tokens = out.prompt_tokens or prompt_tokens
                    cached = out.cached_tokens or cached
                    if out.finished:
                        finish = out.finish_reason
                        stop_seq = bool(out.stopped_by_stop_sequence)
                        matched = out.matched_stop
        except TimeoutError:
            if not deadline.expired():
                raise
            logger.warning(
                "VLM non-streaming generate timed out after %ss",
                params.get("timeout_seconds"),
            )
            return timed_out
        if finish == "cancel":
            raise asyncio.CancelledError()
        if reasoning:
            parts = ["<think>", *reasoning, "</think>", *parts]
        return {
            "text": "".join(parts),
            "finish_reason": "stop" if finish == "stop" else "length",
            "model": self.model_name,
            "created": int(time.time()),
            "reasoning_tokens": thinking,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": generated,
            "cached_tokens": cached,
            "prompt_logprobs": prompt_scores,
            "logprobs": lps if params.get("logprobs") else None,
            "stopped_by_stop_sequence": stop_seq,
            "matched_stop": matched,
        }

    def _orphan_key(self, messages, params: dict) -> str | None:
        from . import orphan_adoption, settings

        if settings.get("YUNSHU_ORPHAN_GRACE_SECONDS") <= 0:
            return None
        return orphan_adoption.request_key(self.model_name, messages, params)

    async def generate_stream(
        self, prompt=None, messages=None, cancel_event=None, orphan_key=_UNSET, **kwargs
    ) -> AsyncIterator[RequestOutput]:
        """Streaming generation. A client that vanishes mid-way parks the generation
        for ``YUNSHU_ORPHAN_GRACE_SECONDS``; an identical request adopts it (see
        ``orphan_adoption``)."""
        from . import orphan_adoption, settings

        if isinstance(prompt, str):
            msgs = [{"role": "user", "content": prompt}]
        else:
            msgs = prompt if prompt is not None else (messages or [])
        if cancel_event is None:
            cancel_event = threading.Event()
        # ``generate`` already derived the key of the identical request: hash the
        # conversation once, not once per layer.
        key = self._orphan_key(msgs, kwargs) if orphan_key is _UNSET else orphan_key

        def start(real_cancel):
            return self._generate_stream_impl(
                messages=msgs, cancel_event=real_cancel, **kwargs
            )

        async with contextlib.aclosing(  # type: ignore[type-var]  # an async generator at runtime
            orphan_adoption.run(
                key,
                start,
                cancel_event,
                float(settings.get("YUNSHU_ORPHAN_GRACE_SECONDS")),
                int(settings.get("YUNSHU_ORPHAN_MAX")),
                # only read to log why a request did not match an orphan
                parts=(lambda: orphan_adoption.key_parts(self.model_name, msgs, kwargs))
                if key
                else None,
            )
        ) as stream:
            # Every request counts exactly once, however it ends (finished, error,
            # cancel, client gone); generate() and the gateway folds both read this.
            thinking = 0
            try:
                async for out in stream:
                    thinking = max(thinking, out.reasoning_tokens or 0)
                    yield out
            finally:
                self._num_requests_processed += 1
                self._total_reasoning_tokens += thinking

    async def _generate_stream_impl(
        self,
        prompt: list[dict] | None = None,
        messages: list[dict] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        seed: int | None = None,
        stop: list[str] | None = None,
        enable_thinking: bool | None = None,
        repetition_penalty: float = 1.0,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        cancel_event: Any = None,
        stop_token_ids: list[int] | None = None,
        xtc_probability: float = 0.0,
        xtc_threshold: float = 0.0,
        **kwargs,
    ) -> AsyncIterator[RequestOutput]:
        """Streaming generation: yields RequestOutput per token."""
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        elif prompt is not None:
            messages = prompt
        else:
            messages = messages or []
        if self._model is None:
            raise RuntimeError("Engine not started")

        from .structural_tag import constrains_initial_output

        tpl_extra = self._request_template_extra(kwargs)
        if cancel_event is None:
            cancel_event = threading.Event()

        # Extract images/audio once, reuse for both pipeline and generation.
        # Per-request identity-based temp tracking (see generate()): avoids the
        # positional-offset race that deleted concurrent/n>1 requests' files.
        _req_temp_files: list[str] = []
        _temp_token = _request_temp_files.set(_req_temp_files)
        try:
            image_paths = await self._extract_images(messages)
            audio_paths = await self._extract_audio(messages)
            videos = await self._resolve_videos(messages, image_paths)

            enable_thinking = self._default_enable_thinking(
                enable_thinking,
                constrained=constrains_initial_output(kwargs.get("json_schema")),
            )
            tpl_extra, enable_thinking = answer_now.resolve(
                tpl_extra,
                enable_thinking,
                self._default_enable_thinking(
                    None,
                    constrained=constrains_initial_output(kwargs.get("json_schema")),
                ),
            )
            self._track_pipeline(kwargs, messages, image_paths, audio_paths)
            self._check_request_supported(image_paths, audio_paths, kwargs, videos)
            _raw_text = self._raw_prompt_text(messages, kwargs)
            await self._settle_rehearsal_early(
                messages, enable_thinking, tpl_extra, raw=_raw_text is not None
            )
        except BaseException:
            # Nothing below owns these files yet: a bad request, a failed decode or a
            # cancel while extracting must not leave decoded media on disk.
            self._release_request_temp_files(_req_temp_files, _temp_token)
            raise

        import uuid

        req_id = f"vlm-{uuid.uuid4().hex[:8]}"

        queue: asyncio.Queue[RequestOutput | None] = asyncio.Queue(maxsize=256)
        # DFlash's copy-index setup can collect the Python heap after its first
        # target token is ready. Let the async consumer deliver that token first.
        first_delivery = (
            threading.Event()
            if getattr(self._batch_runner, "draft_kind", None) == "dflash"
            else None
        )

        # Capture event loop for thread-safe queue writes from executor thread.
        # asyncio.Queue.put_nowait() is NOT thread-safe — must schedule puts
        # via call_soon_threadsafe.
        _loop_for_queue = asyncio.get_running_loop()

        _safe_queue = _ThreadSafeQueue(queue, _loop_for_queue)

        try:
            runner_params = self._runner_kwargs(
                max_tokens=max(1, int(max_tokens)),
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                seed=seed,
                stop=stop,
                stop_token_ids=stop_token_ids,
                repetition_penalty=repetition_penalty,
                logprobs=logprobs,
                top_logprobs=top_logprobs,
                enable_thinking=enable_thinking,
                thinking_budget=kwargs.get("thinking_budget"),
                cancel_event=cancel_event,
                kwargs={
                    **kwargs,
                    "xtc_probability": xtc_probability,
                    "xtc_threshold": xtc_threshold,
                },
            )
        except BaseException:
            self._release_request_temp_files(_req_temp_files, _temp_token)
            raise

        runner_params["first_delivery"] = first_delivery
        from .request_tracker import current_request_info

        _latency_info = current_request_info.get()

        def _prepare():
            _marks = getattr(_latency_info, "latency_marks", {})
            _marks["template_start"] = time.perf_counter()
            ids, pkw, salt = self._runner_input(
                messages,
                image_paths,
                audio_paths,
                enable_thinking,
                tpl_extra,
                raw_text=_raw_text,
                videos=videos,
            )
            self._settle_rehearsal(ids)
            _marks["template_end"] = time.perf_counter()
            return _RunnerCall(
                self._stream_vlm_runner_text,
                ids,
                req_id,
                _safe_queue,
                prompt_kwargs=pkw,
                apc_semantic_hash=salt,
                prompt_cache_plan=self._resolve_prompt_cache_plan(
                    kwargs.get("prompt_cache_plan"),
                    messages,
                    ids,
                    pkw,
                    enable_thinking,
                    tpl_extra,
                    kwargs.get("prompt_cache_options")
                    or {"ttl": kwargs.get("prompt_cache_retention")},
                ),
                **runner_params,
            )

        _lease = self._take_active_lease("stream")
        loop = asyncio.get_running_loop()

        async def _stream_job():
            try:
                # Templating + media encoding on the MLX thread; tokens are then
                # consumed off it (the runner's driver needs that thread).
                from .grammar_compile import prepare_constraint

                call, _ = await asyncio.gather(
                    loop.run_in_executor(self._executor, _prepare),
                    prepare_constraint(kwargs.get("json_schema")),
                )
            except Exception as e:
                logger.error(f"VLM stream error: {e}", exc_info=True)
                _safe_queue.put_nowait(
                    RequestOutput(
                        request_id=req_id,
                        new_text="",
                        finish_reason="error",
                        finished=True,
                        error=str(e),
                    )
                )
                _safe_queue.put_nowait(None)
                return

            def _consume():
                try:
                    call()
                finally:
                    with contextlib.suppress(Exception):
                        _safe_queue.put_nowait(None)

            await loop.run_in_executor(self._runner_consumers(), _consume)

        stream_task = asyncio.ensure_future(_stream_job())

        # The executor owns the model lease. A disconnected ASGI task can be
        # cancelled during an await in the async generator's cleanup, so its
        # finally block cannot be the sole owner of this counter. Release only
        # after the Metal worker actually exits.
        def _release_worker_lease(_future):
            self._release_active_lease(token=_lease)

        stream_task.add_done_callback(_release_worker_lease)

        # the gateway passes timeout_seconds=req.timeout (chat.py), but this
        # read the wrong key 'timeout' → a user-set per-request timeout was SILENTLY
        # ignored and the inactivity timeout was permanently hardcoded to 300s. The
        # non-streaming twin (generate, ~line 1578) correctly reads 'timeout_seconds'.
        # Only a client-set timeout applies: a fixed default also fired during
        # legitimate long prefills (a 200K-token prompt takes ~390 s before its
        # first token); a gone client is handled by the disconnect cancel.
        _timeout_seconds = (
            kwargs.get("timeout_seconds") or kwargs.get("timeout") or None
        )
        _prompt_tokens_count = 0
        _completion_tokens_count = 0
        _model_id = self.model_name

        _ended_normally = False
        _reply_parts: list[tuple[str, str]] = []
        _finish_seen: str | None = None

        try:
            while True:
                try:
                    output = await asyncio.wait_for(
                        queue.get(), timeout=_timeout_seconds
                    )
                except TimeoutError:
                    logger.warning(
                        f"VLM stream timeout: no token for {_timeout_seconds}s"
                    )
                    # Stop the runner row; it only stops when it sees the event.
                    cancel_event.set()
                    yield RequestOutput(
                        request_id=req_id,
                        new_text="",
                        finish_reason="error",
                        finished=True,
                        error=f"Streaming timeout: no token for {_timeout_seconds}s",
                    )
                    break
                if output is None:
                    _ended_normally = True
                    break
                if output.finished and output.finish_reason != "error":
                    _ended_normally = True
                    _finish_seen = output.finish_reason
                if output.new_text:
                    _reply_parts.append((output.new_text, output.current_state))
                if output.prompt_tokens > 0:
                    _prompt_tokens_count = output.prompt_tokens
                if output.completion_tokens > 0:
                    _completion_tokens_count = output.completion_tokens
                # Record TTFT in Prometheus on the first token
                if output.ttft_ms > 0:
                    try:
                        from . import gateway_link

                        gateway_link.metrics().observe_histogram(
                            "ttft_seconds",
                            output.ttft_ms / 1000.0,
                            labels={"model_id": self.model_name},
                        )
                        self._count_prefix_cache(output.cached_tokens or 0)
                    except Exception:
                        pass
                yield output
                # The caller has resumed after handling this chunk. This also
                # releases promptly when a parser needs another token before
                # it can produce a visible fragment.
                if first_delivery is not None and output.new_text:
                    first_delivery.set()
        finally:
            if first_delivery is not None:
                first_delivery.set()
            # Record in ServerMetrics for VLM streaming
            try:
                from .server_metrics import get_server_metrics

                get_server_metrics().record_request_complete(
                    prompt_tokens=_prompt_tokens_count,
                    completion_tokens=_completion_tokens_count,
                    model_id=_model_id,
                )
            except Exception:
                pass
            if not stream_task.done():
                # Only an abnormal exit (client gone, error, timeout) cancels. The
                # cancel event is shared with the router, which reads it after the
                # stream ends: setting it on a normal finish (runner still winding
                # down) reported a spurious "cancelled".
                if not _ended_normally:
                    cancel_event.set()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.shield(stream_task)
            _safe_queue.close()
            # Drain remaining queue items to unblock the executor thread
            # so it can observe the cancellation and exit promptly.
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            if _ended_normally and not cancel_event.is_set():
                self._maybe_rehearse(
                    messages,
                    next_turn.reply_text(_reply_parts),
                    finish_reason=_finish_seen,
                    completion_tokens=_completion_tokens_count,
                    prompt_tokens=_prompt_tokens_count,
                    enable_thinking=enable_thinking,
                    tpl_extra=tpl_extra,
                    has_media=bool(image_paths or audio_paths or videos),
                    kwargs=kwargs,
                )
            # This async generator is driven step-by-step from a separate task by
            # the SSE keepalive wrapper, so this finally can run in a different
            # contextvars.Context than the one .set() ran in — reset() would then
            # raise "Token was created in a different Context". File cleanup below
            # uses the closure list, not the ContextVar, so a failed reset is safe.
            self._release_request_temp_files(_req_temp_files, _temp_token)

    def _release_request_temp_files(self, req_files: list[str], token) -> None:
        """Drop one request's context var and delete exactly the files it registered."""
        with contextlib.suppress(ValueError):
            _request_temp_files.reset(token)
        _mine = list(req_files)
        if _mine:
            _mine_set = set(_mine)
            with self._temp_files_lock:
                if self._temp_files is not None:
                    self._temp_files[:] = [
                        f for f in self._temp_files if f not in _mine_set
                    ]
        self._cleanup_temp_files(_mine)

    # -- next-turn rehearsal (YUNSHU_NEXT_TURN_PREFILL) ---------------------------------

    def _cancel_rehearsal(self) -> None:
        """Stop an unfinished rehearsal at its next prefill atom (no prompt to compare)."""
        ev = getattr(self, "_rehearsal_cancel", None)
        if ev is not None:
            ev.set()

    def _peek_prompt_ids(
        self, messages: list[dict], enable_thinking: bool | None, tpl_extra: dict | None
    ) -> list[int]:
        """Token ids of a request's prompt without touching MLX (any thread)."""
        text = self._format_prompt(
            messages, enable_thinking=enable_thinking, template_extra=tpl_extra
        )
        bos = getattr(self._tokenizer, "bos_token", None)
        add_special = not (isinstance(bos, str) and bos and text.startswith(bos))
        return list(
            self._text_prompt_cache.prefix_tokens.encode(
                self._tokenizer, text, add_special_tokens=add_special
            )
        )

    async def _settle_rehearsal_early(
        self,
        messages: list[dict],
        enable_thinking: bool | None,
        tpl_extra: dict | None,
        raw: bool = False,
    ) -> None:
        """A request arrived: adopt or cancel the running rehearsal BEFORE queueing behind it.

        The request's own tokenization runs on the single MLX executor, which is busy with the
        rehearsal's prefill; deciding there would only cancel after the atom. Decide here, from
        the event loop, with a token peek that needs no MLX."""
        state = getattr(self, "_rehearsal_state", None)
        if state is None:
            return
        has_media = any(
            isinstance(m.get("content"), list)
            and any(
                isinstance(p, dict) and p.get("type") not in (None, "text")
                for p in m["content"]
            )
            for m in messages
        )
        if raw or has_media or not state.submitted:
            # media, or no work running yet (the start delay): nothing to adopt, no tokens needed
            state.cancel_event.set()
            return
        try:
            ids = await asyncio.get_running_loop().run_in_executor(
                None, self._peek_prompt_ids, messages, enable_thinking, tpl_extra
            )
        except Exception:
            logger.debug("rehearsal peek failed; cancelling", exc_info=True)
            state.cancel_event.set()
            return
        self._settle_rehearsal(ids)

    def _settle_rehearsal(self, ids: list[int]) -> None:
        """A real request's prompt is known: adopt the running rehearsal or cancel it."""
        state = getattr(self, "_rehearsal_state", None)
        if state is None:
            return
        covered = 0
        manager = getattr(self, "_apc_backend", None)
        probe = getattr(manager, "resident_prefix_len", None)
        if probe is not None:
            try:
                covered = int(probe(ids))
            except Exception:
                covered = 0
        verdict = state.arrive(ids, covered)
        logger.debug("next-turn rehearsal vs arriving request: %s", verdict)

    def _maybe_rehearse(
        self,
        messages: list[dict],
        reply: str,
        *,
        finish_reason: str | None,
        completion_tokens: int,
        enable_thinking: bool | None,
        tpl_extra: dict | None,
        has_media: bool,
        kwargs: dict,
        prompt_tokens: int = 0,
    ) -> None:
        mode = settings.get("YUNSHU_NEXT_TURN_PREFILL")
        if mode in (None, False, "", "off", "boundary", "decode"):
            return  # decode: the runner stored the reply's decode cache when it ended
        if kwargs.get("raw_prompt"):
            return  # a raw /v1/completions prompt is not a chat turn to rehearse
        reason = next_turn.ineligible_reason(
            finish_reason=finish_reason,
            completion_tokens=completion_tokens,
            reply=reply,
            has_media=has_media,
            has_tools=bool(kwargs.get("_tool_spec") or kwargs.get("tools")),
            constrained=bool(kwargs.get("json_schema") or kwargs.get("grammar")),
        )
        if reason is not None:
            logger.debug("next-turn rehearsal ineligible: %s", reason)
            next_turn.record("ineligible")
            return
        from .kernels import preempt

        if not preempt.supported():
            # a diverging request would wait for the whole 2048-token atom
            logger.debug("next-turn rehearsal ineligible: prefill is not preemptible")
            next_turn.record("ineligible")
            return
        if self._active_count > 1 or self._batch_runner is None:
            logger.debug("next-turn rehearsal ineligible: engine busy")
            next_turn.record("ineligible")
            return  # other work is waiting: the GPU is not idle
        # Concurrent completions can both schedule a delayed rehearsal. Cancel the
        # previous owner before replacing its handle, or arriving requests can only
        # cancel the newest task and the orphan keeps prefilling beside decode.
        self._cancel_rehearsal()
        # created here, not in the task: a request arriving before the task first runs must
        # still be able to cancel it
        ev = threading.Event()
        ev.preemptible = True  # type: ignore[attr-defined]  # read by the runner (kernels/preempt)
        self._rehearsal_cancel = ev
        state = next_turn.RehearsalState(ev)
        self._rehearsal_state = state
        task = asyncio.ensure_future(
            self._rehearse(
                messages,
                reply,
                enable_thinking,
                tpl_extra,
                str(mode),
                state,
                prompt_tokens,
            )
        )
        self._rehearsal_task = task

    async def _rehearse(
        self,
        messages: list[dict],
        reply: str,
        enable_thinking: bool | None,
        tpl_extra: dict | None,
        mode: str = "stride",
        state: next_turn.RehearsalState | None = None,
        prompt_tokens: int = 0,
    ) -> None:
        loop = asyncio.get_running_loop()
        if state is None:
            state = next_turn.RehearsalState(threading.Event())
            self._rehearsal_cancel = state.cancel_event
            self._rehearsal_state = state
        ev = state.cancel_event
        rehearsal_messages = next_turn.with_reply(messages, reply)
        marker = self._chatml_head_marker()
        tokenizer = self._tokenizer

        def _prepare():
            full = self._tokenize_with_cache(
                rehearsal_messages,
                enable_thinking=enable_thinking,
                template_extra=tpl_extra,
            ).tolist()
            ids = next_turn.cut_before_user_turn(
                full,
                marker[0] if marker else None,
                lambda toks: tokenizer.decode(list(toks)),
            )
            if ids is None or ev.is_set():
                return None
            stride = int(getattr(self, "_apc_prefill_stride", 0) or 0)
            manager = self._apc_backend  # the YunshuAPCManager itself
            guard = int(getattr(manager, "exact_cache_guard_tokens", 1) or 1)
            if getattr(manager, "prefill_alignment", 0) == 64:
                target = next_turn.aligned_rehearsal_length(
                    len(ids), guard, prompt_tokens=prompt_tokens
                )
                if target is None:
                    return None
                ids = full[:target]
            elif mode == "exact":
                # end exactly at the next turn's header: the manager's turn boundary is
                # the checkpoint, the guard token is the header itself
                ids = full[: len(ids) + guard]
            else:
                target = next_turn.rehearsal_length(
                    len(ids), stride, guard, prompt_tokens=prompt_tokens
                )
                if target is None:
                    return None
                ids = ids[:target]
            params = self._runner_kwargs(
                max_tokens=1,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                seed=None,
                stop=None,
                stop_token_ids=[],
                repetition_penalty=1.0,
                logprobs=False,
                top_logprobs=None,
                enable_thinking=enable_thinking,
                thinking_budget=None,
                cancel_event=ev,
                kwargs={},
            )
            state.set_ids(ids)
            if manager is not None:
                manager.keep_prior_for = tuple(map(int, ids))
            return _RunnerCall(
                self._generate_vlm_runner_text,
                ids,
                extras={},
                prompt_kwargs=None,
                apc_semantic_hash=None,
                prompt_cache_plan=self._resolve_prompt_cache_plan(
                    None,
                    rehearsal_messages[:-1],
                    ids,
                    None,
                    enable_thinking,
                    tpl_extra,
                    {"ttl": None},
                ),
                **params,
            )

        started = False
        call = None
        try:
            # Wait first, prepare after: preparing tokenizes the whole conversation on the MLX
            # executor, which a back-to-back request would queue behind (warm TTFT +10-17 ms).
            delay = float(settings.get("YUNSHU_NEXT_TURN_DELAY_S") or 0.0)
            if delay > 0:
                await asyncio.sleep(delay)
            if ev.is_set():
                next_turn.record("cancelled")
                return
            call = await loop.run_in_executor(
                self._executor,  # type: ignore[arg-type]  # ScopedExecutor
                _prepare,
            )
            if call is None:
                logger.debug("next-turn rehearsal skipped (no clean cut)")
                return
            if not state.submit():
                next_turn.record("cancelled")
                return
            next_turn.record("started")
            started = True
            t0 = time.perf_counter()
            extras: dict = call.keywords["extras"]
            outcome = await loop.run_in_executor(self._runner_consumers(), call)
            cached = int(outcome[5]) if outcome and len(outcome) > 5 else -1
            cancelled = ev.is_set()
            next_turn.record(
                "cancelled" if cancelled else "completed",
                0 if cancelled else int(extras.get("prompt_tokens") or 0),
            )
            logger.info(
                "next-turn rehearsal: prompt %s tokens, %s cached, done in %.2fs%s",
                extras.get("prompt_tokens"),
                cached,
                time.perf_counter() - t0,
                " (cancelled)" if cancelled else "",
            )
        except (Exception, asyncio.CancelledError):
            logger.debug("next-turn rehearsal ended", exc_info=True)
            if started and ev.is_set():
                next_turn.record("cancelled")
        finally:
            if getattr(self, "_rehearsal_cancel", None) is ev:
                self._rehearsal_cancel = None
            if getattr(self, "_rehearsal_state", None) is state:
                self._rehearsal_state = None
            # keep_prior_for stays set: the SSD write of the rehearsal's checkpoint completes in
            # the background after this task ends, and its supersede hook must still skip the
            # previous request (a tombstone there vetoes a retry's RAM hit). The next
            # rehearsal replaces it.

    def backend_capabilities(self, lm: Any = None) -> Any:
        """This backbone's cache layout via the shared ``model_backend`` layer
        (memoized); callers use it to describe cache layout."""
        if self._backend_caps is not None:
            return self._backend_caps
        from .model_backend import BackendKind, derive_capabilities

        if lm is None:
            lm = self._model.language_model
        layers = []
        try:
            from mlx_vlm.models.cache import make_prompt_cache

            layers = make_prompt_cache(lm)
        except Exception:
            logger.debug("VLM cache probe failed; assuming non-reusable", exc_info=True)
        # A get_rope_index / _rope_deltas method means position lives outside
        # the cache (mRoPE-style).
        is_mrope = hasattr(lm, "get_rope_index") or hasattr(lm, "_rope_deltas")
        caps = derive_capabilities(BackendKind.VLM, layers, is_mrope=is_mrope)
        self._backend_caps = caps
        return caps

    # ── Round-driver generation path (APC + MTP + sampling + constraints) ──

    @classmethod
    def is_spec_model_type(cls, model_type: object) -> bool:
        """True for a top-level config model_type whose arch manifest declares a speculative drafter."""
        return registry.is_spec_model_type(model_type)

    def _memory_total_bytes(self) -> int:
        from .apc_manager import total_memory_bytes
        from .memory_admission import effective_total_bytes

        return effective_total_bytes(
            total_memory_bytes(), settings.get("YUNSHU_MAX_MEMORY_GB")
        )

    def _memory_plan(self, weights: int, apc_gb: float, model_path):
        from . import fallbacks
        from .memory_admission import (
            GIB,
            default_reserve_bytes,
            kv_bytes_per_token,
            plan_load,
        )

        total = self._memory_total_bytes()
        reserve = settings.get("YUNSHU_MEMORY_RESERVE_GB")
        config = getattr(self, "_config", {}) or {}
        kv_per_token = kv_bytes_per_token(config)
        if kv_per_token == 0:
            fallbacks.record(
                "memory_plan_kv_unknown",
                f"{config.get('model_type') or 'unknown'}: load plan with no readable KV geometry",
            )
        return plan_load(
            total,
            weights,
            apc_gb,
            kv_per_token=kv_per_token,
            reserve_bytes=(
                int(float(reserve) * GIB)
                if reserve is not None
                else default_reserve_bytes(total)
            ),
            model_path=model_path,
        )

    def _build_memory_gate(
        self, measure: bool = False, packed_chunk: int | None = None
    ):
        """The admission gate. ``measure``: the generic layer serves this model, so its real cache cost per
        token and prefill workspace are measured on the model's own forward (short prefills) instead of read
        from the config geometry alone. ``packed``: ``(flash_next, prefill chunk)`` of a packed layer
        (Qwen3.5 / Flash-Next): the same two measurements go through that layer's own prefill path."""
        if not settings.get("YUNSHU_MEMORY_ADMISSION"):
            return None
        from .memory_admission import build_gate

        measured = None
        workspace = None
        from . import expert_stream

        # streamed experts: the probes run on shapes only, without reading the experts from disk
        with expert_stream.dry_run(getattr(self, "_estream_arenas", None)):
            if measure:
                from .round_driver import generic
                from .round_driver.layer import build_layer, language_model

                lm = language_model(self._model)
                slots = build_layer(
                    self._model, "generic", model_type=self._config.get("model_type")
                )
                only = (
                    slots.state.prefill_only.slots if slots.state.prefill_only else ()
                )
                try:
                    measured = generic.measure_cache_cost(lm, only)
                except Exception:
                    logger.warning("cache cost probe failed", exc_info=True)
                try:
                    workspace = generic.measure_prefill_workspace(lm)
                except Exception:
                    logger.warning("prefill workspace probe failed", exc_info=True)
            elif packed_chunk is not None:
                from .round_driver import probe
                from .round_driver.driver import CHUNK, LONG_CHUNK, LONG_FROM
                from .round_driver.layer import build_layer

                chunk = packed_chunk
                layer = build_layer(self._model)
                long_from = LONG_FROM if chunk == CHUNK else 1 << 60
                try:
                    measured = probe.measure_cache_cost(
                        layer,
                        chunk,
                        long_from,
                        LONG_CHUNK,
                        split=self._key_plan().split_invariant,
                    )
                except Exception:
                    logger.warning("cache cost probe failed", exc_info=True)
                try:
                    workspace = probe.measure_prefill_workspace(
                        layer,
                        chunk,
                        long_from,
                        LONG_CHUNK,
                        split=self._key_plan().split_invariant,
                    )
                except Exception:
                    logger.warning("prefill workspace probe failed", exc_info=True)
                logger.info(
                    "Memory admission probe (%s layer): cache %s B/token, prefill workspace %s",
                    layer.name,
                    measured,
                    workspace,
                )
        gate = build_gate(
            self._config,
            measured=measured,
            workspace=workspace,
            total_bytes=self._memory_total_bytes(),
            ceiling_gb=settings.get("YUNSHU_MAX_MEMORY_GB"),
            reserve_gb=settings.get("YUNSHU_MEMORY_RESERVE_GB"),
        )
        arenas = getattr(self, "_estream_arenas", None)
        if (
            gate is not None
            and arenas
            and measure
        ):
            # the generic layer's layer-major prefill snapshots the cache at every checkpoint inside a step
            gate.ckpt_per_token = gate.kv_per_token
            gate.ckpt_fixed = int(getattr(measured, "fixed", 0) or 0)
            gate.ckpt_spans = max(
                0, expert_stream.STEP_TOKENS // expert_stream.APC_GRID - 1
            )
            gate.prefill_span = (
                expert_stream.STEP_TOKENS
            )  # a layer-major step expands the slots of 16384 tokens at once
        if gate is not None and getattr(self, "_apc_backend", None) is not None:
            # what the checkpoint flush copies, as a multiple of the KV bytes (memory_admission.APC_FLUSH_KV_FACTOR)
            gate.flush_per_token = int(gate.kv_per_token * APC_FLUSH_KV_FACTOR)
        if gate is not None:
            logger.info(
                "Memory admission: KV %.0f KiB/token, keeping %.1f GiB free",
                gate.kv_per_token / 1024,
                gate.reserve / (1 << 30),
            )
        return gate

    def _apc_memory_gb(self) -> float:
        """APC RAM budget in GiB: ``YUNSHU_APC_MEMORY_GB``, else sized from the
        machine's memory and the model's weights (0 disables the cache). Either way it
        shrinks to what the resident weights, the OS reserve and a minimum KV leave."""
        from .apc_manager import auto_memory_gb

        budget = settings.get("YUNSHU_APC_MEMORY_GB")
        weights = 0
        with contextlib.suppress(OSError):
            weights = sum(
                p.stat().st_size for p in Path(self._model_path).glob("*.safetensors")
            )
        if budget is not None:
            gb = float(budget)
        else:
            gb = auto_memory_gb(self._memory_total_bytes(), weights)
            logger.info("APC RAM budget: %.0f GiB (auto)", gb)
        if gb > 0 and settings.get("YUNSHU_MEMORY_ADMISSION"):
            import mlx.core as mx

            plan = self._memory_plan(
                int(mx.get_active_memory()) or weights, gb, self._model_path
            )
            for note in plan.notes:
                logger.warning("Memory plan: %s", note)
            gb = plan.apc_gb
        return gb

    def _chatml_head_marker(self) -> tuple[int, int] | None:
        """Token ids of ``<|im_start|>`` and ``user`` when the chat template is ChatML: the
        end of the system turn (system prompt + tools) is then a checkpoint position, so a
        new session with the same head reuses it."""
        tok = self._tokenizer
        template = getattr(tok, "chat_template", None) or ""
        if not (isinstance(template, str) and "<|im_start|>" in template):
            return None
        try:
            start = tok.convert_tokens_to_ids("<|im_start|>")
            user = tok.encode("user", add_special_tokens=False)
            if start is None or start == getattr(tok, "unk_token_id", None):
                return None
            return (int(start), int(user[0])) if len(user) == 1 else None
        except Exception:
            logger.debug("no ChatML head marker", exc_info=True)
            return None

    def _apc_disk_namespace(self) -> str:
        """Directory namespace of this checkpoint's states on disk.

        ``yunshu_engine.apc.fingerprint``: the path, the weight files (names, sizes, mtimes), the
        config / tokenizer / chat-template / preprocessor contents and the cache layout
        (KV precision, mlx-vlm's adapter schema and exact-cache format). Re-quantizing,
        replacing or re-tokenizing a checkpoint in place, or a layout change, selects a
        fresh namespace and never reads back the old states.
        """
        from mlx_vlm.apc_adapters import ADAPTER_SCHEMA_VERSION

        from yunshu_engine.apc.fingerprint import checkpoint_fingerprint

        return checkpoint_fingerprint(
            self._model_path,
            extra={
                "kv_precision": settings.get("YUNSHU_KV_PRECISION"),
                "apc_adapter_schema": ADAPTER_SCHEMA_VERSION,
                "apc_layout": "exact_cache_v1",
                **self._family_hooks().fingerprint_extra(),
                "prefill_kernel": self._prefill_kernel_id(),
                "shared_prefix_invariant": bool(
                    getattr(self, "_prefix_invariant_dispatch", False)
                ),
            },
            digest_size=8,
        )

    def _prefill_kernel_id(self) -> str:
        """The arithmetic of prefill chunks (``lane_linear.prefill_kernel_id``) when the lane
        projections serve this model's prefill, else ``"stock"``."""
        from .blocks import linear as lane_linear

        model = getattr(self, "_model", None)
        lm = getattr(model, "language_model", None)
        from . import arithmetic_id

        plan = self._key_plan()
        split = plan.split_invariant
        matmul = "stock"
        single_row = ""
        if lm is not None:
            modules = [m for _, m in lm.named_modules()]
            lanes = any(isinstance(m, lane_linear.LaneLinear) for m in modules)
            import mlx.nn as nn

            from .kernels import batch_invariant

            invariant = lanes or (
                batch_invariant.is_installed()
                and any(isinstance(m, nn.QuantizedLinear) for m in modules)
            )
            if lanes:
                matmul = arithmetic_id.linear_id(plan)
            # Old AR requests used stock attention for short prefill tails;
            # do not restore those checkpoints into the invariant lone-row path.
            if invariant:
                single_row = "+single-row-invariant-v1"
        stride = getattr(self, "_apc_prefill_stride", 0)
        grid = f"+apc-grid{stride}-v2" if stride else ""
        if split:
            from .kernels import attn_prefill

            grid = f"+split64-v1+{attn_prefill.arithmetic_id()}"
        from . import ane_ffn_runtime
        from .kernels import variants

        return variants.compose_kernel_id(
            matmul=matmul,
            gdn=arithmetic_id.gdn_id(plan),
            single_row=single_row,
            grid=grid,
            ane=ane_ffn_runtime.kernel_suffix(),
        )

    def _install_apc_identity(self, lm) -> None:
        """Make every APC key (RAM and SSD) depend on this checkpoint's identity, and
        have the SSD tier check what it reads back against the live model.

        mlx-vlm folds ``lm.apc_key_dependencies()`` into every request's extra hash, so a
        checkpoint revision (weights, config, tokenizer, layout) that differs from the one
        that wrote a state can never match it, even when the file sits in a shared
        directory. The validator rejects a state whose layer classes, offsets or
        geometry do not fit the model (a corrupt or foreign file).
        """
        identity = self._apc_disk_namespace()
        kernel = self._prefill_kernel_id()
        lm.apc_key_dependencies = lambda: (f"yunshu-checkpoint:{identity}:{kernel}",)
        disk = getattr(self._apc_backend, "disk", None)
        if disk is None or not hasattr(disk, "validator"):
            return
        from .apc_manager import check_loaded_cache
        from .mtp_checkpoint import mtp_head_layers

        try:
            template = lm.make_cache()
        except Exception:
            template = None
        args = getattr(lm, "args", None)
        kv_heads = getattr(args, "num_key_value_heads", None)
        # the config's explicit head_dim; the module property derives it from the hidden size
        # and heads, which is wrong when a family sets head_dim itself
        head_dim = getattr(args, "head_dim", None) or getattr(lm, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = None

        # the round driver's MTP drafting checkpoints carry the head's KV after the target's
        # (mlx-vlm's text config drops mtp_num_hidden_layers: read the checkpoint's config)
        head_layers = mtp_head_layers(self._model_path)
        disk.validator = lambda tokens, cache: check_loaded_cache(
            tokens, cache, template, kv_heads, head_dim, head_layers
        )

    def _apc_disk_tier(self):
        """The APC SSD tier (on by default; ``YUNSHU_APC_DISK=0`` switches it off).

        Holds evicted prefix checkpoints (incl. hybrid recurrent state) so a
        long document or agent session revisited after RAM eviction (or a restart) is
        read back instead of re-prefilled. Namespaced by checkpoint; capped by
        ``YUNSHU_APC_DISK_GB``. Directory: ``YUNSHU_APC_DISK_DIR``, else
        ``~/.yunshu/cache/apc``.
        """
        from . import paths

        path = paths.apc_dir()
        if path is None:
            return None
        from yunshu_engine.apc.disk_budget import resolve_cap_gb

        from .apc_manager import SpillDiskStore

        max_gb = resolve_cap_gb(settings.get("YUNSHU_APC_DISK_GB"), path)
        from .apc_storage import parse_tiers

        lower_specs = parse_tiers(settings.get("YUNSHU_APC_DISK_TIERS"))
        # with lower tiers the budget hands what it would delete to the background mover (it
        # deletes only when no lower tier can take the file, or the mover is far behind)
        hard_gb = max_gb
        try:
            if lower_specs:
                from .apc_storage import TieredDiskStore

                disk = TieredDiskStore(
                    path,
                    namespace=self._apc_disk_namespace(),
                    num_workers=1,
                    max_bytes=int(hard_gb * (1 << 30)) if hard_gb > 0 else None,
                )
                disk.soft_cap_bytes = int(max_gb * (1 << 30)) if max_gb > 0 else 0
            else:
                disk = SpillDiskStore(
                    path,
                    namespace=self._apc_disk_namespace(),
                    num_workers=1,
                    max_bytes=int(max_gb * (1 << 30)) if max_gb > 0 else None,
                )
        except Exception:
            logger.warning("APC disk tier unavailable at %s", path, exc_info=True)
            return None
        try:
            from yunshu_engine.apc import disk_budget
            from yunshu_engine.apc.fingerprint import checkpoint_fingerprint

            # one budget for the whole directory (every namespace / model together)
            budget = disk_budget.budget_for(
                path,
                cap_bytes=int(hard_gb * (1 << 30)) if hard_gb > 0 else 0,
                label="APC disk",
            )
            disk.attach_budget(budget)
            disk_budget.write_marker(
                disk.dir,
                str(self._model_path),
                checkpoint_fingerprint(self._model_path, digest_size=8),
            )
            budget.enforce(keep={disk.dir.name})
        except Exception:
            logger.warning("APC disk budget unavailable", exc_info=True)
        if lower_specs:
            self._attach_lower_tiers(disk, path, lower_specs)
        logger.info("APC disk tier at %s (cap %.0f GiB, root-wide)", disk.dir, max_gb)
        try:
            from yunshu_engine.blocks import window_store

            # beside the APC root, not inside it: the root-wide budget owns that tree
            root = disk.dir.parent
            window_store.set_disk(
                root.with_name(root.name + ".dflash-window") / disk.dir.name,
                getattr(disk, "budget", None),
            )
        except Exception:
            logger.warning("drafter window disk store unavailable", exc_info=True)
        return disk

    def _attach_lower_tiers(self, disk, primary_path, specs) -> None:
        """Profile the primary SSD and every lower tier, build the lower tiers (own budget and
        reserve per volume) and start the background mover."""
        from yunshu_engine.apc import disk_budget
        from yunshu_engine.apc.fingerprint import checkpoint_fingerprint

        from . import paths
        from .apc_storage import FileTier, ProfileStore, TierSpec, profile_for

        store = ProfileStore(paths.home() / "cache" / "apc-device-profiles.json")
        disk.profile = profile_for(TierSpec(primary_path), store)
        encoding = str(settings.get("YUNSHU_APC_DISK_ENCODING"))
        ns = disk.dir.name
        for spec in specs:
            prof = profile_for(spec, store)
            cap_gb = disk_budget.resolve_cap_gb(spec.cap_gib, spec.path)
            budget = None
            try:
                budget = disk_budget.budget_for(
                    spec.path,
                    cap_bytes=int(cap_gb * (1 << 30)) if cap_gb > 0 else 0,
                    label=f"APC disk tier {spec.path}",
                )
            except Exception:
                logger.warning(
                    "APC storage tier %s: no budget", spec.path, exc_info=True
                )
            try:
                tier = FileTier(
                    spec,
                    ns,
                    prof,
                    cap_bytes=int(cap_gb * (1 << 30)),
                    budget=budget,
                    encoding=encoding,
                )
            except Exception:
                logger.warning(
                    "APC storage tier %s unavailable", spec.path, exc_info=True
                )
                continue
            tier.reprofile = lambda spec=spec: profile_for(spec, store, force=True)
            with contextlib.suppress(Exception):
                disk_budget.write_marker(
                    tier.dir,
                    str(self._model_path),
                    checkpoint_fingerprint(self._model_path, digest_size=8),
                )
            disk.add_lower(tier)
            if prof is None:
                logger.warning(
                    "APC storage tier %s: not profiled, not used until it is", spec.path
                )
            else:
                logger.info(
                    "APC storage tier %s (%s): read %.0f MB/s, write %.0f MB/s, latency %.1f ms, cap %.0f GiB",
                    spec.path,
                    tier.name,
                    prof.read_bps / 1e6,
                    prof.write_bps / 1e6,
                    prof.latency_s * 1e3,
                    cap_gb,
                )
        disk.start_mover()

    def _family_hooks(self):
        """The loaded model's install hooks (made on first use when the engine was not loaded here)."""
        hooks = self.__dict__.get("_hooks")
        if hooks is None:
            hooks = self._hooks = registry.load_hooks(getattr(self, "_config", None))
        return hooks

    def _round_driver_wanted(self, lm) -> bool:
        """The multi-row round driver serves the models whose family hooks claim a packed layer for them
        (``LoadHooks.wants_round_driver``: Qwen3.5 dense / MoE with bf16 or int8 KV when the lane arithmetic is
        ready; Flash-Next unconditionally). With
        speculation off (``YUNSHU_DRAFT=off``) the same driver decodes without drafting, so speculation
        on equals speculation off bit for bit (one arithmetic, rows never draft)."""
        if self._family_hooks().wants_round_driver(lm):
            return True
        logger.info("Round driver: no packed model layer serves this model")
        return False

    def _checked_prefill_alignment(self) -> int:
        """The APC checkpoint alignment the layer plan derives: 64 when the split-invariant prefill kernels are installed
        AND every block of every layer is covered by them, else 0 (MODM M-9). The plan never claims more than the installed
        kernels (a layer the kernels do not cover keeps the strict span-plan match); when it claims less the disagreement is
        counted as a ``plan_alignment_mismatch`` fallback. A model the probes cannot walk keeps the installed-kernels value."""
        from . import fallbacks
        from .arch import plan_build

        installed = bool(
            self._split_prefill
        )  # the load's split decision (the family install label)
        legacy = 64 if installed else 0
        import time

        t0 = time.perf_counter()
        try:
            plan, derived = plan_build.plan_for_engine(
                self._model.language_model, split_installed=installed
            )
            logger.info(
                "plan build %.1f ms (%d layers)",
                (time.perf_counter() - t0) * 1000.0,
                len(plan.layers),
            )
            plan_build.log_plan(plan, logger)
        except Exception as exc:
            fallbacks.record("plan_build_failed", f"{type(exc).__name__}: {exc}")
            return legacy
        self._layer_plan = plan  # the plan the driver stamps its segments from and names the APC arithmetic with
        if derived != legacy:
            detail = f"plan {derived} vs installed kernels {legacy}: {plan.summary()}"
            fallbacks.record("plan_alignment_mismatch", detail)
        return derived

    def _key_plan(self):
        """The layer plan that names this model's APC arithmetic and whose split bit every prompt segment carries
        (the empty, non-split plan before the kernels are installed or when the plan cannot be built)."""
        from .arch.plan import EMPTY_PLAN

        if getattr(self, "_split_prefill", None) is None:
            return EMPTY_PLAN
        if "_layer_plan" not in self.__dict__:
            self._checked_prefill_alignment()
        return self.__dict__.get("_layer_plan", EMPTY_PLAN)

    def _build_batch_runner(self, model_path: str):
        """Build the runner that serves every request of this model.

        APC (prefix cache, ``YUNSHU_APC_MEMORY_GB``; 0 disables it) for every
        family whose cache has no sliding window. Speculative decoding
        (checkpoint MTP head, or ``YUNSHU_DRAFT``) and its verify kernels are
        Qwen3.5-family only (an arch manifest with SPEC_MTP / SPEC_DFLASH); ``YUNSHU_MTP=0`` disables the
        MTP draft.
        """
        from .batch_runner import BatchRunner
        from .kernels import gpu_probe, nax_prefill
        from .memory_admission import PREFILL_STEP
        from .utils.hardware import is_paravirtual_metal

        gpu_probe.log_nax_note()  # an M5 on a macOS without NAX kernels runs, slower: say so once at load

        nax_prefill.disable()
        from .kernels import gdn_prefill

        gdn_prefill.disable()
        from .kernels import attn_prefill

        attn_prefill.disable()
        from .kernels import arming as lane_sum_policy

        lane_sum_policy.configure_sum_policy(False)

        if is_paravirtual_metal():
            # air64's stock BF16 prefix arithmetic differs by prefill span.
            # Keep cold upstream forwards, without APC or custom verify/cache kernels.
            logger.warning(
                "Apple Paravirtual Metal: generic-layer round driver without APC or speculation"
            )
            self._prefix_invariant_dispatch = False
            self._apc_prefill_stride = 0
            runner = BatchRunner(self._model, self._processor, executor=self._executor)
            runner.clear_on_idle = bool(getattr(self, "_mx_large_model", False))
            runner.stop_tokens = set(self._get_eos_ids())
            runner.inflight = lambda: self._active_count
            from .round_driver.driver import RoundDriver
            from .round_driver.layer import build_layer

            # the model's own forward per row, no APC: the stock cold forwards, on the one driver
            runner.driver = RoundDriver(
                self._model,
                layer=build_layer(self._model, "generic"),
                stop_tokens=runner.stop_tokens,
                chunk=PREFILL_STEP,
                apc=None,
            )
            return runner

        spec_family = self.is_spec_model_type(self._config.get("model_type"))
        lm = self._model.language_model
        hooks = self._family_hooks()
        traits = registry.traits(self._config.get("model_type"))
        own_forward = hooks.own_forward
        use_driver = spec_family and self._round_driver_wanted(lm)
        # Every other model runs the generic layer: its own upstream forward per row, no drafter, no verify
        # kernels, no lane projections (the stock arithmetic is the contract there).
        generic_layer = not use_driver
        if generic_layer:
            if spec_family:
                logger.warning(
                    "Speculative decoding is not available for %s on the round driver (no packed model "
                    "layer for it yet); it decodes plain on the model's own forward",
                    self._config.get("model_type"),
                )
                from . import fallbacks

                fallbacks.record(
                    "spec_unsupported",
                    f"model_type {self._config.get('model_type')!r}: spec family refused by the round "
                    "driver; plain decode on the generic layer",
                )
            spec_family = False
        driver_lanes = 0
        if use_driver and not own_forward:
            # Row-invariant lane projections everywhere (before any verify
            # kernel install repacks them): the round driver's rows, and the
            # upstream paths that still serve image prompts, both use them.
            from .blocks import linear as lane_linear

            lanes = lane_linear.convert(lm)
            driver_lanes = lanes["converted"]
            if lm.args.tie_word_embeddings:
                lm._yunshu_lane_head = lane_linear.lane_head(lm.model.embed_tokens)
            logger.info(
                "Round driver: %d lane projections (%d skipped)",
                lanes["converted"],
                len(lanes["skipped"]),
            )
        drafter = None
        draft_kind = "mtp"
        from . import spec_select
        from .mtp_checkpoint import (
            is_mtp_capable,
            mtp_head_problem,
            unindexed_mtp_warning,
        )

        warning = unindexed_mtp_warning(model_path)
        if warning:
            logger.warning(warning)
            fallbacks.record("mtp_head_unindexed", warning)
        choice = spec_select.choose(
            self._config,
            spec_family=spec_family,
            mtp_capable=spec_family and is_mtp_capable(model_path),
        )
        external = choice.drafter
        if choice.kind != "none":
            logger.info("Speculative decoding: %s (%s)", choice.kind, choice.reason)
        elif own_forward or spec_family:
            problem = mtp_head_problem(model_path)
            note_missing_mtp_head(problem)
            logger.info(
                "Speculative decoding: off (drafting off: %s)",
                problem or choice.reason,
            )
        if external:
            # DFlash drafter directory, e.g. incoai/Qwen3.8-27B-DFlash2.
            from mlx_vlm.speculative.drafters import (
                load_drafter,
                validate_drafter_compatibility,
            )

            try:
                drafter, draft_kind = load_drafter(external)
                validate_drafter_compatibility(self._model, drafter, draft_kind)
            except Exception:
                if not choice.automatic:
                    raise
                logger.warning(
                    "DFlash drafter %s is not usable; falling back to MTP",
                    external,
                    exc_info=True,
                )
                fallbacks.record(
                    "dflash_drafter_unusable", f"{external}: falling back to MTP"
                )
                drafter, draft_kind = None, "mtp"
            if draft_kind == "dflash":
                hooks.prepare_dflash_drafter(
                    drafter, lm, int(settings.get("YUNSHU_DRAFT_BITS"))
                )
        if drafter is None and choice.kind in ("mtp", "dflash"):
            # "dflash" here means the automatic drafter failed to load.
            from mlx_vlm.speculative.drafters import validate_drafter_compatibility

            if is_mtp_capable(model_path):
                drafter = hooks.load_draft_head(self._config, model_path)
                validate_drafter_compatibility(self._model, drafter, "mtp")
        block = settings.get("YUNSHU_MTP_BLOCK_SIZE")
        from . import serving_kernels

        kernels, block = serving_kernels.install(
            self._model,
            self._config,
            drafter=drafter,
            draft_kind=draft_kind,
            spec_family=spec_family,
            model_path=model_path,
            tokenizer=getattr(self, "_tokenizer", None),
            block=block,
            driver_lanes=driver_lanes,
            hooks=hooks,
        )
        self._split_prefill = bool(getattr(hooks, "split_label", None))
        hooks.release()
        self._prefix_invariant_dispatch = bool(kernels and kernels.get("invariant"))
        # After the kernels: the identity names the prefill matmul they installed.
        self._apc_prefill_stride = apc_prefill_stride(
            spec_family,
            bool((kernels or {}).get("invariant")),
            own_forward,
            _prefill_step(traits, PREFILL_STEP) if own_forward else PREFILL_STEP,
            generic=generic_layer,
        )
        # family-agnostic: restores any exact native KV/Arrays cache without the detached copy
        from .kernels import buffer_cache, cache_restore

        cache_restore.install()
        if spec_family and not own_forward:
            from .kernels import preempt

            preempt.install()
        cache_gib = settings.get("YUNSHU_PREFILL_BUFFER_CACHE_GB")
        if cache_gib is None:
            import mlx.core as _mx

            from .apc_manager import total_memory_bytes

            ceiling = settings.get("YUNSHU_MAX_MEMORY_GB")
            cache_gib = buffer_cache.auto_limit_gib_for_weights(
                total_memory_bytes(),
                _mx.get_active_memory(),
                int(float(ceiling) * (1 << 30)) if ceiling else None,
            )
        buffer_cache.install(float(cache_gib))
        budget = self._apc_memory_gb()
        # cache off (budget 0) still builds a plan-only manager: a prompt's span plan must not depend on the cache
        plan_only = budget <= 0
        if (
            self._apc_backend is None
            and getattr(self, "_apc_plan_manager", None) is None
        ):
            # A rotating cache cannot be assembled from dense KV blocks, but
            # its native snapshot includes the window, absolute offset and
            # ring index. Upstream's grouped plan checks that every component
            # has a restore contract before admitting exact checkpoints.
            from mlx_vlm.apc import semantic_extra_hash

            from .apc_manager import YunshuAPCManager, prefix_cache_refusal

            refusal = prefix_cache_refusal(lm)
            self._apc_refusal = refusal
            if refusal is not None:
                # a structural decision, not a degraded path: counted and logged, not a kernel fallback
                from . import engagement

                engagement.count("apc_not_admitted")
                logger.info(
                    "prefix cache not admitted for %s: %s", self._model_path, refusal
                )
            else:
                warm_mode = "off" if plan_only else str(settings.get("YUNSHU_APC_WARM"))
                share = float(settings.get("YUNSHU_APC_WARM_SHARE"))
                warm_gb = budget * share if warm_mode != "off" else 0.0
                boundary_tokens: list[int] = []
                assistant_header = None
                message_end = None
                if self._apc_prefill_stride and self._tokenizer is not None:
                    # Generation guards end at these tags. A later cold chat
                    # must finish the same prefix forward before assistant text.
                    for marker in ("<think>", "</think>"):
                        ids = self._tokenizer.encode(marker, add_special_tokens=False)
                        if len(ids) == 1:
                            boundary_tokens.append(int(ids[0]))
                    start_ids = self._tokenizer.encode(
                        "<|im_start|>", add_special_tokens=False
                    )
                    role_ids = self._tokenizer.encode(
                        "assistant", add_special_tokens=False
                    )
                    end_ids = self._tokenizer.encode(
                        "<|im_end|>", add_special_tokens=False
                    )
                    if len(start_ids) == len(role_ids) == len(end_ids) == 1:
                        assistant_header = (int(start_ids[0]), int(role_ids[0]))
                        message_end = int(end_ids[0])
                manager = YunshuAPCManager(
                    num_blocks=512,
                    block_size=16,
                    disk=None if plan_only else self._apc_disk_tier(),
                    overrides={
                        "memory_max_gb": 0.01 if plan_only else budget - warm_gb,
                        **(
                            {"memory_reserve_gb": settings.get("YUNSHU_APC_RESERVE_GB")}
                            if settings.get("YUNSHU_APC_RESERVE_GB") is not None
                            else {}
                        ),
                    },
                    head_marker=self._chatml_head_marker(),
                    warm_mode=warm_mode,
                    warm_bytes=int(warm_gb * (1 << 30)),
                    prefill_stride=self._apc_prefill_stride,
                    prefill_alignment=self._checked_prefill_alignment(),
                    prefill_boundary_tokens=tuple(boundary_tokens),
                    prefill_assistant_header=assistant_header,
                    prefill_message_end=message_end,
                    persist_on_store=(
                        not plan_only and settings.get("YUNSHU_APC_PERSIST") == "store"
                    ),
                    prefill_turn_boundary=(
                        settings.get("YUNSHU_NEXT_TURN_PREFILL")
                        in ("boundary", "exact")
                    ),
                )
                if self._text_mode:
                    # the text fast path reuses no prefix shorter than 32 tokens (min_prefix_length): a tiny shared
                    # head (a warm-up's 21 tokens) would otherwise split a cold prompt's prefill and change its bits
                    manager.exact_cache_min_tokens = max(
                        manager.exact_cache_min_tokens, 32
                    )
                if plan_only:
                    self._apc_plan_manager = manager
                else:
                    self._apc_backend = manager
                    if registry.apc_capacity(self._config) is None:
                        from . import fallbacks

                        text = self._config.get("text_config") or {}
                        fallbacks.record(
                            "apc_capacity_unmeasured",
                            f"{text.get('model_type') or self._config.get('model_type')}: APC admits every prompt, "
                            "no resident-size calibration for this family/shape",
                        )
                    self._install_apc_identity(lm)
                    self._apc_semantic_hash = semantic_extra_hash(
                        image_hash=0,
                        media={"audio": None, "video": None},
                        model=lm,
                        processor=self._processor,
                    )
        if drafter is not None and draft_kind == "dflash":
            if kernels is not None:
                hooks.configure_dflash_serving(lm, drafter, kernels)
        runner = BatchRunner(
            self._model,
            self._processor,
            apc_manager=self._apc_backend,
            apc_semantic_hash=self._apc_semantic_hash,
            drafter=drafter,
            draft_block_size=int(block) if block else None,
            apc_admit=self._apc_capacity_allows,
            draft_kind=draft_kind,
            executor=self._executor,
            prefix_invariant=self._prefix_invariant_dispatch,
        )
        runner.clear_on_idle = bool(getattr(self, "_mx_large_model", False))
        runner.stop_tokens = set(self._get_eos_ids())
        runner.inflight = lambda: self._active_count
        if drafter is not None:
            built = hooks.warm(self._model)
            if built:
                logger.info("Family kernel plans built at load: %d", built)
        runner.memory_gate = self._build_memory_gate(
            measure=generic_layer,
            packed_chunk=(
                (_prefill_step(traits, 0) if own_forward else _round_prefill_chunk())
                if use_driver
                else None
            ),
        )
        if runner.memory_gate is not None:
            runner.memory_gate.held_release = runner.held_decode_bytes
        apc = self._apc_backend
        # Caches the ledger lists by owner and counts as room for every host's admission (an image or speech request
        # can ask for them back): the finished reply's held cache, then the prefix cache's RAM entries.
        owner = getattr(self, "_model_path", None) or "engine"
        runner.register_ledger_source(
            f"held_reply:{owner}",
            runner.held_decode_bytes,
            lambda _want: runner.release_held_decode(),
            order=2,
        )
        if apc is not None:
            runner.register_ledger_source(
                f"apc_ram:{owner}", apc.resident_bytes, apc.shed_ram, order=1
            )
        if (
            runner.memory_gate is not None
            and runner.memory_gate.workspace is not None
            and apc is not None
        ):
            gate = runner.memory_gate
            # APC RAM entries are evictable before a prefill, so admission counts them as free room;
            # and (unless the user fixed it) a store keeps what the next turn of that conversation needs.
            gate.apc_resident = apc.resident_bytes
            if settings.get("YUNSHU_APC_RESERVE_GB") is None and hasattr(
                apc, "reserve_policy"
            ):
                apc.reserve_policy = gate.apc_reserve_bytes
        # Ragged decode attention for the speculative lane (the dense-lane route
        # of every model with qwen3_5 attention; lossless; measured 2026-09-29).
        # KV precision is the user's memory/quality choice.
        precision = settings.get("YUNSHU_KV_PRECISION")
        from .blocks import kv as ragged_kv

        if (
            use_driver
            and not own_forward
            and ragged_kv.install(self._model.language_model)
            and ragged_kv.supports(self._model.language_model)
        ):
            runner.ragged_kv = precision
            logger.info(
                "KV precision: %s (decode rows of the packed attention)", precision
            )
        elif precision != "bf16" and not generic_layer:
            # a setting the packed layer cannot honour fails the load, naming it (never a quiet bf16 KV)
            raise RuntimeError(
                f"YUNSHU_KV_PRECISION={precision} is not available for this model on the round driver "
                "(its attention is not Qwen3.5-family: Flash-Next keeps a bf16 KV); unset it"
            )
        row_mode = None  # the generic layer's row drafter, for the engaged log line
        if generic_layer:
            from .arch import registry as arch_registry
            from .round_driver.composed import ComposedLayer
            from .round_driver.driver import RoundDriver
            from .round_driver.layer import language_model

            lm_generic = language_model(self._model)
            row_drafters = self._generic_row_drafters(model_path)
            row_mode = generic_draft_mode(
                row_drafters, bool(settings.get("YUNSHU_NGRAM_DEFAULT"))
            )
            # text checkpoints only: the dense layer was measured on mlx-lm text models, not on VLM towers
            # the dense layer's slot buffers carry bf16 / int8 KV; auto and 2-4 bit KV quantization run on the
            # generic layer (kernels/quant_kv.py)
            quant_kv = getattr(self, "_text_kv_precision", "bf16") in (
                "auto",
                "q2",
                "q3",
                "q4",
            )
            dense_ok = (
                self._text_mode
                and not quant_kv
                and arch_registry.adapter("dense").probe(lm_generic)
            )
            adapter = arch_registry.adapter("dense" if dense_ok else "generic")
            kv_format = (
                getattr(self, "_text_kv_precision", "bf16")
                if self._text_mode
                else precision
            )
            if kv_format == "int8" and not adapter.caps.kv_int8:
                raise RuntimeError(
                    "int8 KV cache (YUNSHU_KV_PRECISION / YUNSHU_KV_QUANT_BITS / kv_cache_quant_bits) is "
                    f"not available for this model on the round driver ({adapter.name} layer); unset it"
                )
            if adapter.name == "dense":
                logger.info("Dense layer: engaged")
            else:
                from . import fallbacks
                from .round_driver import dense as dense_layer

                reason = (
                    "KV quantization (auto / 2-4 bit) runs on the generic layer"
                    if quant_kv
                    else "not a text-only checkpoint"
                    if not self._text_mode
                    else dense_layer.why_not(lm_generic) or "unsupported"
                )
                logger.info("Dense layer: not applicable (generic layer): %s", reason)
                fallbacks.record("dense_layer_unsupported", reason)
            runner.driver = RoundDriver(
                self._model,
                layer=ComposedLayer(
                    adapter,
                    lm_generic,
                    model_type=self._config.get("model_type"),
                    prefill_only_room=runner.memory_gate.prefill_room
                    if runner.memory_gate
                    else None,
                ),
                kv_format=kv_format,
                plan=self._key_plan(),
                stop_tokens=runner.stop_tokens,
                chunk=PREFILL_STEP,
                apc=self._apc_backend,
                row_drafters=row_drafters,
            )
        if use_driver:
            from .round_driver.driver import RoundDriver
            from .round_driver.layer import build_layer

            runner.driver = RoundDriver(
                self._model,
                layer=build_layer(self._model),
                plan=self._key_plan(),
                drafter=drafter if draft_kind == "mtp" else None,
                dflash_drafter=drafter if draft_kind == "dflash" else None,
                plain_verify=drafter is None,
                stop_tokens=runner.stop_tokens,
                # a non-split-invariant family prefills on the grid the APC checkpoints sit on
                # (apc_prefill_stride), so a hit runs the spans a cold prompt did
                chunk=_prefill_step(traits, 0)
                if own_forward
                else _round_prefill_chunk(),
                apc=self._apc_backend,
                apc_plan=getattr(self, "_apc_plan_manager", None),
                kv_format=hooks.kv_format or precision,
                max_draft=_max_draft(traits, block) if own_forward else None,
            )
        logger.info(
            "Batch runner: apc=%s draft=%s block=%s verify_kernels=%s kv=%s",
            f"{self._apc_backend.memory_max_bytes / 2**30:.1f}GiB"
            if self._apc_backend is not None
            else "off",
            draft_kind if drafter is not None else (row_mode or "off"),
            block or "default",
            kernels,
            precision if use_driver else "bf16",
        )
        logger.info("Round driver layer: %s", "generic" if generic_layer else "packed")
        return runner

    def _generic_row_drafters(self, model_path: str):
        """Draft LM (``YUNSHU_DRAFT_MODEL``) / Gemma-4 assistant (``YUNSHU_GEMMA4_ASSISTANT``) drafters
        of the generic layer, for requests that ask for speculation (``spec_decode``)."""
        draft = settings.get("YUNSHU_DRAFT_MODEL")
        declared = registry.traits(self._config.get("model_type")).assistant_setting
        assistant = settings.get(declared) if declared else None
        requested = assistant or any(
            settings.get(n) for n in registry.assistant_settings()
        )
        head_mode = settings.get("YUNSHU_GENERIC_HEAD")
        self._generic_head_default = head_mode == "default"
        if not (draft or requested or head_mode != "off"):
            return None
        if requested and not assistant:
            logger.warning(
                "the assistant-drafter setting is ignored: this model declares no assistant drafter"
            )
            fallbacks.record(
                "assistant_setting_ignored", "this model declares no assistant drafter"
            )
        from .round_driver.draftlm import build_row_drafters

        room = None
        if head_mode != "off" and settings.get("YUNSHU_MEMORY_ADMISSION"):
            import mlx.core as mx

            from .memory_admission import GIB, default_reserve_bytes

            total = self._memory_total_bytes()
            reserve = settings.get("YUNSHU_MEMORY_RESERVE_GB")
            keep = (
                int(float(reserve) * GIB)
                if reserve is not None
                else default_reserve_bytes(total)
            )
            room = total - keep - int(mx.get_active_memory())
            from .memory_admission import available_bytes

            free = available_bytes()
            if (
                free is not None
            ):  # what the host can still hand out, not just the ceiling arithmetic
                room = min(room, free - keep)
        drafters = build_row_drafters(
            self._model.language_model,
            model_path,
            draft,
            assistant,
            checkpoint_head=head_mode != "off",
            head_room_bytes=room,
            mtp_head=registry.traits(self._config.get("model_type")).mtp_head,
        )
        if drafters is None or drafters.head is None:
            self._generic_head_default = False
        return drafters

    def _build_text_constraint(self, json_schema):
        if json_schema is None:
            return None
        try:
            if isinstance(json_schema, dict) and json_schema.get("type") in (
                "regex",
                "choice",
                "cfg",
            ):
                from .grammar_constraint import ConstraintFactory

                gtype = json_schema["type"]
                grammar = {
                    "regex": json_schema.get("pattern", ""),
                    "choice": json_schema.get("choices", []),
                    "cfg": json_schema.get("grammar", ""),
                }[gtype]
                return ConstraintFactory.create(gtype, grammar, self._tokenizer)
            from .grammar_constraint import build_json_constraint

            if isinstance(json_schema, str) and json_schema == "json_object":
                return build_json_constraint(None, self._tokenizer)
            return build_json_constraint(json_schema, self._tokenizer)
        except Exception as exc:
            raise ValueError("Grammar constraint initialization failed") from exc

    def _reasoning_markers(self) -> tuple[int | None, int | None, str, str, bool]:
        """Single-token reasoning open/close ids for this tokenizer.

        ``<think>`` / ``</think>`` (Qwen, most models) or Gemma-4's
        ``<|channel>`` / ``<channel|>`` (whose reasoning starts with a
        ``thought`` channel label). Returns ``(open_id, close_id, open_text,
        close_text, channel)``; ids are None when the model has neither."""
        cached = getattr(self, "_reasoning_markers_cache", None)
        if cached is None:
            try:
                ts = self._tokenizer.encode("<think>", add_special_tokens=False)
                te = self._tokenizer.encode("</think>", add_special_tokens=False)
            except Exception:
                ts = te = []
            if len(ts) == 1 and len(te) == 1:
                cached = (ts[0], te[0], "<think>", "</think>", False)
            else:
                co, cc = getattr(self, "_reasoning_channel_ids", (None, None))
                if co is not None and cc is not None:
                    cached = (co, cc, "<|channel>", "<channel|>", True)
                else:
                    cached = (None, None, "<think>", "</think>", False)
            self._reasoning_markers_cache = cached
        return cached

    def _tool_call_marker_id(self) -> int | None:
        """Token id of ``<tool_call>`` when the tokenizer has it as one token, else None."""
        cached = self.__dict__.get("_tool_call_marker_cache", False)
        if cached is False:
            try:
                ids = self._tokenizer.encode("<tool_call>", add_special_tokens=False)
            except Exception:
                ids = []
            cached = int(ids[0]) if len(ids) == 1 else None
            self._tool_call_marker_cache = cached
        return None if cached is None else int(cached)

    def _runner_events(self, input_ids, **kw):
        """``_runner_events_impl`` plus the optional generated-vs-delivered capture
        (``YUNSHU_DEBUG_STREAM_CAPTURE``)."""
        tools = kw.pop("tool_recovery_tools", None)
        events = self._runner_events_impl(input_ids, tools_declared=bool(tools), **kw)
        if tools:
            from .tool_format import formats_for_tokenizer
            from .tool_thinking import recover_tool_events

            formats = formats_for_tokenizer(self._tokenizer)
            observation = next(
                (f.observation_token for f in formats if f.observation_token), ""
            )
            if observation:
                ids = self._tokenizer.encode(observation, add_special_tokens=False)
                if len(ids) == 1 and ids[0] not in (kw.get("stop_token_ids") or []):
                    events = recover_tool_events(
                        events, observation_id=ids[0], formats=formats, tools=tools
                    )
        path = settings.get_str("YUNSHU_DEBUG_STREAM_CAPTURE")
        if not path:
            yield from events
            return
        ids: list[int] = []
        pieces: list[str] = []
        finish = None
        prompt_list: list[int] = []
        round_trip = None
        with contextlib.suppress(Exception):
            from .roundtrip_capture import RoundTripTracker, flatten_ids

            prompt_list = flatten_ids(input_ids)
            tracker = getattr(self, "_roundtrip_tracker", None)
            if tracker is None:
                tracker = self._roundtrip_tracker = RoundTripTracker()
            round_trip = tracker.observe_prompt(prompt_list)
        try:
            for event in events:
                text, token, _state, finish_reason = event[:4]
                if token is not None:
                    ids.append(int(token))
                pieces.append(text)
                finish = finish_reason or finish
                yield event
        finally:
            with contextlib.suppress(Exception):
                row = {
                    "prompt_tokens": len(input_ids),
                    "token_ids": ids,
                    "pieces": pieces,
                    "text": "".join(pieces),
                    "finish": finish,
                    "round_trip": round_trip,
                }
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                with open(path, "a") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._roundtrip_tracker.add(prompt_list, ids)

    def _count_prefix_cache(self, cached_tokens: int) -> None:
        """Prefix-cache hit / miss counter for one request (the fast path's accounting, per first token)."""
        try:
            from . import gateway_link

            gateway_link.metrics().inc_counter(
                "kv_prefix_cache_hits"
                if cached_tokens > 0
                else "kv_prefix_cache_misses",
                labels={"model_id": self.model_name},
            )
        except Exception:
            logger.debug("prefix cache counter failed", exc_info=True)

    def _clamp_to_context(self, prompt_tokens: int, max_tokens: int) -> int:
        return clamp_to_context(self._model, prompt_tokens, max_tokens)

    def _runner_events_impl(
        self,
        input_ids: mx.array,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        seed: int | None,
        stop: list[str] | None,
        stop_token_ids: list[int] | None,
        repetition_penalty: float,
        frequency_penalty: float,
        presence_penalty: float,
        logit_bias: dict | None,
        json_schema,
        enable_thinking: bool | None,
        thinking_budget: int | None,
        cancel_event: Any,
        stats: Any,
        prompt_kwargs: dict | None = None,
        apc_semantic_hash: int | None = None,
        prompt_cache_plan: dict | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        prompt_logprobs: int | None = None,
        min_tokens: int = 0,
        ignore_eos: bool = False,
        suppress_tokens: list[int] | None = None,
        top_n_sigma: float = 0.0,
        xtc_probability: float = 0.0,
        xtc_threshold: float = 0.0,
        typical_p: float = 1.0,
        mirostat: int = 0,
        mirostat_tau: float = 5.0,
        mirostat_eta: float = 0.1,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_sequence_breakers: list | None = None,
        tool_spec: dict | None = None,
        tools_declared: bool = False,
        first_delivery: threading.Event | None = None,
        spec_decode: bool = False,
        logits_processors: list | None = None,
        lora_adapter: str | None = None,
    ):
        """Yield ``(text, token_id, state, finish_reason, thinking_tokens, logprob)``.

        ``logprob`` is the token's {"token_id", "logprob", "top_logprobs"} entry
        when ``logprobs`` is requested, else ``None``.

        ``finish_reason`` is set only on the last event: "stop" (EOS or stop
        string), "length", "budget" (thinking budget reached) or "cancel".
        """
        from .batch_runner import (
            ConstraintProcessor,
            TokenMaskProcessor,
            build_penalty_processors,
        )
        from .structural_tag import constrains_initial_output
        from .text_utils import StopHoldbackBuffer
        from .text_utils import clean_special_tokens as _clean_special_tokens

        max_tokens = clamp_to_context(
            getattr(self, "_model", None), len(input_ids), max_tokens
        )
        processors = build_penalty_processors(
            repetition_penalty, frequency_penalty, presence_penalty, logit_bias
        )
        if not suppress_tokens:  # the request's own list wins over the model's default
            suppress_tokens = self._generation_suppress_ids() or None
            if suppress_tokens:
                from . import engagement

                engagement.count("generation_suppress_default")
        mask_kw = {
            "suppress": suppress_tokens,
            "min_tokens": min_tokens,
            "ignore_eos": ignore_eos,
            "top_n_sigma": top_n_sigma,
        }
        if TokenMaskProcessor.active(**mask_kw):
            processors.append(
                TokenMaskProcessor(eos_ids=list(self._get_eos_ids()), **mask_kw)
            )
        if dry_multiplier:
            from .sampler_extras import DryProcessor, dry_breaker_ids
            from .sampler_math import DEFAULT_DRY_BREAKERS

            processors.append(
                DryProcessor(
                    dry_multiplier,
                    dry_base,
                    dry_allowed_length,
                    dry_breaker_ids(
                        self._tokenizer,
                        DEFAULT_DRY_BREAKERS
                        if dry_sequence_breakers is None
                        else dry_sequence_breakers,
                    ),
                )
            )
        if logits_processors:
            from .batch_runner import CustomLogitsProcessor

            processors.extend(CustomLogitsProcessor(p) for p in logits_processors)
        constraint = self._build_text_constraint(json_schema)
        from .structured_report import backend_name, report

        stats.structured_output = report(
            "mlx-vlm",
            json_schema,
            backend_name(constraint),
            enforced=constraint is not None,
        )
        constraint_guide: Any = None
        if constraint is not None:
            from .constrained_spec import ConstraintGuide

            assert self._tokenizer is not None
            constraint_guide = ConstraintGuide(
                ConstraintProcessor(constraint, self._tokenizer),
                int(
                    (self._config.get("text_config") or {}).get("vocab_size")
                    or self._config.get("vocab_size")
                    or len(getattr(self._tokenizer, "_tokenizer", self._tokenizer))
                ),
            )

        stop_ids = set() if ignore_eos else set(self._get_eos_ids())
        stop_ids.update(stop_token_ids or [])
        stop_strings = [s for s in (stop or []) if s]
        holdback = StopHoldbackBuffer(stop_strings)
        detok = self._tokenizer.detokenizer
        detok.reset()
        # text length of each token fed to the holdback (the last few: what a stop string can span)
        fed: collections.deque[int] = collections.deque(maxlen=256)

        def stop_fired() -> None:
            """A stop string completed: say which, and how many consumed tokens lie wholly in the stop or after it
            (they are not part of the reply, so usage must not count them)."""
            stats.stop_string_hit = True
            stats.stop_string = holdback.matched
            left, dropped = holdback.dropped_chars, 0
            while fed and left > 0 and fed[-1] <= left:
                left -= fed.pop()
                dropped += 1
            stats.stop_dropped_tokens = dropped

        def drain_tail(reasoning: bool) -> tuple[str, bool]:
            """The text still held back at the end, and whether a stop string completed in
            it (only in the final detokenizer flush; stop strings never apply to reasoning)."""
            detok.finalize()
            last = _clean_special_tokens(detok.last_segment)
            if fed:
                fed[-1] += len(last)  # the flushed bytes belong to the last token
            tail = holdback.feed(last) + holdback.flush()
            hit = holdback.stop_hit and not reasoning
            if hit:
                stop_fired()
            return tail, hit

        think_start, think_end, open_text, close_text, channel = (
            self._reasoning_markers()
        )
        # Qwen3.x templates open <think> at the end of the prompt when thinking
        # is on, so generation starts inside the reasoning block; streaming
        # clients rely on current_state to split reasoning from content.
        in_think = False
        # Gemma channel reasoning begins with a "thought" label line.
        label_buf: str | None = None
        if think_start is not None:
            tail = list(input_ids[-64:])
            if think_start in tail:
                last_open = len(tail) - 1 - tail[::-1].index(think_start)
                in_think = think_end is None or think_end not in tail[last_open + 1 :]
        thinking_tokens = 0
        count = 0
        tool_marker = (
            self._tool_call_marker_id() if (tool_spec or tools_declared) else None
        )
        guide = self._tool_guide(tool_spec, in_think)
        if constraint_guide is not None and constrains_initial_output(json_schema):
            # Generation starts inside an open <think>: the grammar binds after the close.
            from .reasoning_gate import ThinkGatedGuide, make_gate

            gate = make_gate(
                prompt_opens_thinking=in_think,
                close_id=think_end,
                eos_ids=self._get_eos_ids(),
                implicit_end_ids=[
                    t for t in (self._tool_call_marker_id(),) if t is not None
                ],
                report=stats.structured_output,
            )
            if gate is not None:
                constraint_guide = ThinkGatedGuide(constraint_guide, gate)
        if constraint_guide is not None:
            from .constrained_spec import CombinedGuide

            guide = (
                CombinedGuide(constraint_guide, guide) if guide else constraint_guide
            )
        if lora_adapter:
            self._load_lora_adapter(lora_adapter)
        for token in self._batch_runner.iter_tokens(
            input_ids,
            adapter=lora_adapter,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            seed=seed,
            logits_processors=processors,
            prompt_kwargs=prompt_kwargs,
            apc_semantic_hash=apc_semantic_hash,
            prompt_cache_plan=prompt_cache_plan,
            cancel_event=cancel_event,
            stats=stats,
            logprobs=bool(logprobs),
            top_logprobs=int(top_logprobs or 0),
            prompt_logprobs=prompt_logprobs,
            thinking_budget=(
                thinking_budget
                if enable_thinking is not False
                and think_start is not None
                and not constrains_initial_output(json_schema)
                else None
            ),
            prompt_preopens_thinking=in_think,
            thinking_start_token=open_text,
            thinking_end_token=close_text,
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,
            xtc_special_tokens=list(self._get_eos_ids()),
            typical_p=typical_p,
            mirostat=mirostat,
            mirostat_tau=mirostat_tau,
            mirostat_eta=mirostat_eta,
            guide=guide,
            ngram=spec_decode,
            first_delivery=first_delivery,
        ):
            count += 1
            stats.consumed = count
            lp = stats.last_logprob if logprobs else None
            if token in stop_ids:
                tail, _ = drain_tail(in_think)
                # EOS inside an open <think> ends the reasoning: its tail is reasoning
                yield (
                    tail,
                    token,
                    "reasoning" if in_think else "normal",
                    "stop",
                    thinking_tokens,
                    lp,
                )
                return
            if think_start is not None and token in (think_start, think_end):
                # The tags only switch state; they are never shown as text.
                in_think = token == think_start
                label_buf = "" if (channel and in_think) else None
                state = "reasoning" if in_think else "normal"
                if lp is not None and count < max_tokens:
                    # a generated token owns one logprobs entry (OpenAI) though the tag shows no text: report it on its own event
                    yield "", token, state, None, thinking_tokens, lp
                if count >= max_tokens:
                    tail, hit = drain_tail(in_think)
                    yield (
                        tail,
                        token,
                        state,
                        "stop" if hit else "length",
                        thinking_tokens,
                        lp,
                    )
                    return
                continue
            if in_think and tool_marker is not None and token == tool_marker:
                # Qwen3.5-family models sometimes open a tool call inside the reasoning
                # block without closing it. The call marker ends reasoning implicitly
                # (vLLM Qwen3ReasoningParser, SGLang Qwen3 detector), else the call is
                # delivered as reasoning text and the client never sees it.
                in_think = False
            if in_think:
                thinking_tokens += 1
            state = "reasoning" if in_think else "normal"
            detok.add_token(token)
            # the same marker strip the fast path applies to output text (engine_text)
            segment = _clean_special_tokens(detok.last_segment)
            if stop_strings and not in_think:
                fed.append(len(segment))
                text = holdback.feed(segment)
                if holdback.contains_stop():
                    stopped_text = holdback.take_stopped()
                    stop_fired()
                    yield (
                        text + stopped_text,
                        token,
                        state,
                        "stop",
                        thinking_tokens,
                        lp,
                    )
                    return
            else:
                text = segment
            if label_buf is not None and in_think:
                # Hold the channel label back until its line ends, then drop it.
                label_buf += text
                if "\n" not in label_buf and len(label_buf) < 32:
                    text = ""
                else:
                    head = label_buf.lstrip()
                    if head.startswith("thought"):
                        head = head[len("thought") :].lstrip("\n")
                    text, label_buf = head, None
            if count >= max_tokens:
                tail, hit = drain_tail(in_think)
                yield (
                    text + tail,
                    token,
                    state,
                    "stop" if hit else "length",
                    thinking_tokens,
                    lp,
                )
                return
            yield text, token, state, None, thinking_tokens, lp
        if stats.finish_reason == "cancel":
            yield "", None, "normal", "cancel", thinking_tokens, None
            return
        tail, hit = drain_tail(in_think)
        yield (
            tail,
            None,
            "reasoning" if in_think else "normal",
            "stop" if hit or count < max_tokens else "length",
            thinking_tokens,
            None,
        )

    # Request knobs no VLM path implements. They are rejected (400 at the
    # gateway) instead of being accepted and silently ignored.
    _UNSUPPORTED_KWARGS: tuple[str, ...] = ()

    # the engine acquires adapters itself (gateway: validate the id, pass it through)
    _self_manages_lora = True

    def get_lora_manager(self):
        """The per-row adapter bank of a text model (None: this engine has no adapters)."""
        return getattr(self, "_lora_manager", None)

    def _load_lora_adapter(self, adapter_id: str | None) -> None:
        """Load a requested adapter on the MLX thread (it wraps the model's projections), once; a request for
        an unknown adapter is an error, never base-model output."""
        if not adapter_id:
            return
        bank = self.get_lora_manager()
        if bank is None or not bank.is_registered(adapter_id):
            raise ValueError(f"LoRA adapter {adapter_id!r} is not registered")
        entry = bank._adapters[adapter_id]
        if entry.is_loaded:
            return
        executor = getattr(self._batch_runner, "_executor", None)
        if executor is None:
            bank.load_adapter(adapter_id)
        else:
            executor.submit(bank.load_adapter, adapter_id).result()

    def _default_enable_thinking(
        self, enable_thinking: bool | None, constrained: bool = False
    ) -> bool | None:
        """Gemma-4's template enables thinking by default but emits inline
        ``thought`` tokens that don't auto-stop; default it off unless the
        caller asked. Applied to streaming and non-streaming alike.

        A JSON-schema / grammar constraint masks the output from its first token,
        so a template that opens ``<think>`` would have the reasoning forced into
        the schema and the content would come back empty. Constrained requests
        therefore default to thinking off unless the caller asked for it."""
        if enable_thinking is not None:
            return enable_thinking
        if getattr(self, "_model_default_thinking", None) is not None:
            return self._model_default_thinking
        if constrained:
            return False
        t = registry.traits(self._config.get("model_type"), self.model_name)
        if t.thinking_default is not None:
            return t.thinking_default
        return self._template_thinking_default()

    def _template_thinking_default(self) -> bool | None:
        """What the chat template does with no ``enable_thinking`` (None: it has no such switch). mlx-lm's tokenizer
        wrapper would fill the gap with True for every template that mentions <think>, which opens the block on the
        0.8B / 2B templates that stay closed unless asked."""
        from .model_card import thinking_default_on

        for name in ("_tokenizer", "_processor"):
            text = getattr(getattr(self, name, None), "chat_template", None)
            if isinstance(text, str) and "enable_thinking" in text:
                return thinking_default_on(text)
        return None

    def _track_pipeline(self, kwargs, messages, image_paths, audio_paths) -> None:
        try:
            from .staged_pipeline import PipelineRequest

            self._pipeline.process(
                PipelineRequest(
                    request_id=kwargs.get("request_id", ""),
                    model_id=self.model_name,
                    images=image_paths or None,
                    audio=audio_paths or None,
                    params={"messages": messages},
                )
            )
        except Exception:
            logger.debug("pipeline tracking failed", exc_info=True)

    def _check_request_supported(
        self, image_paths, audio_paths, kwargs, videos=None
    ) -> None:
        unsupported = [k for k in self._UNSUPPORTED_KWARGS if kwargs.get(k)]
        adapter = kwargs.get("lora_adapter")
        if adapter and self.get_lora_manager() is None:
            raise ValueError(
                f"lora_adapter is not supported for model {self.model_name!r} (no adapters registered)"
            )
        if unsupported:
            raise ValueError(
                f"{', '.join(unsupported)} is not supported for multimodal (VLM) models"
            )
        if self._batch_runner is None:
            raise RuntimeError("VLM engine has no batch runner (model not loaded)")
        if (image_paths or videos) and not self._has_vision:
            raise ValueError(
                f"model {self.model_name!r} has no vision encoder; image input is "
                "not supported"
            )
        if audio_paths and not getattr(self, "_has_audio", True):
            raise ValueError(
                f"model {self.model_name!r} has no audio encoder; audio input is "
                "not supported"
            )
        if (image_paths or audio_paths or videos) and self._processor is None:
            raise RuntimeError(
                f"model {self.model_name!r} has no mlx_vlm processor; media input "
                "cannot be prepared (see load-time logs)"
            )

    @staticmethod
    def _raw_prompt_text(messages: list[dict], kwargs: dict) -> str | None:
        """The text of a ``/v1/completions`` string prompt (sent as-is, no chat template),
        or None for a chat prompt."""
        if not kwargs.get("raw_prompt"):
            return None
        content = messages[0].get("content") if len(messages) == 1 else None
        if not isinstance(content, str):
            raise ValueError("raw_prompt needs exactly one string prompt")
        return content

    def _runner_input(
        self,
        messages: list[dict],
        image_paths: list[str],
        audio_paths: list[str],
        enable_thinking: bool | None,
        template_extra: dict | None,
        raw_text: str | None = None,
        videos: list | None = None,
    ):
        """Template + tokenize (and encode media) for one request on the MLX
        thread. Returns ``(token_ids, prompt_kwargs, apc_semantic_hash)``."""
        if raw_text is not None:
            # Raw completion: tokenize the string exactly as the text engines do.
            from .text_utils import encode_raw_prompt

            raw_ids = encode_raw_prompt(self._tokenizer, raw_text)
            return self._non_empty_ids(list(raw_ids)), None, None
        if image_paths or audio_paths or videos:
            whole = [v for v in videos or () if isinstance(v, LoadedVideo)]
            counts = [v.count for v in videos or () if isinstance(v, FrameGroup)]
            prompt = self._apply_vlm_template_with_cache(
                messages,
                enable_thinking=enable_thinking,
                num_audios=len(audio_paths),
                max_images=len(image_paths) if image_paths else None,
                template_extra=template_extra,
                frame_counts=counts or None,
            )
            ids, pkw, salt = self._batch_runner.prepare_media(
                prompt,
                image_paths=image_paths,
                audio=self._audio_arg(audio_paths) if audio_paths else None,
                videos=[v.frames for v in whole] if whole else None,
                video_metadata=[v.metadata for v in whole] if whole else None,
            )
            return self._non_empty_ids(cast(list[int], ids.tolist())), pkw, salt
        ids = self._tokenize_with_cache(
            messages, enable_thinking=enable_thinking, template_extra=template_extra
        )
        return self._non_empty_ids(cast(list[int], ids.tolist())), None, None

    @staticmethod
    def _non_empty_ids(ids: list[int]) -> list[int]:
        from .context_budget import require_non_empty_prompt

        require_non_empty_prompt(
            ids
        )  # EmptyPromptError, the gateway's 400 on every path
        return ids

    def _resolve_prompt_cache_plan(
        self,
        plan,
        messages,
        ids,
        prompt_kwargs,
        enable_thinking,
        template_extra,
        cache_options=None,
    ):
        if plan is None:
            from .prompt_caching import openai_plan

            plan = openai_plan(messages, cache_options)
        if plan is None:
            return None
        if not (plan.get("markers") or plan.get("tools")):
            if (cache_options or {}).get("mode") == "explicit":
                plan["resolved"] = True
                return plan
            return None
        from .prompt_caching import (
            expanded_boundaries,
            rendered_boundaries,
            trim_safe_shadow,
        )

        if prompt_kwargs is None:
            prompt = self._format_prompt(messages, enable_thinking, template_extra)
            shadow = self._format_prompt(
                trim_safe_shadow(plan["messages"], plan["markers"]),
                enable_thinking,
                template_extra,
            )
            rendered_ids = ids
        else:
            # The same pure template builder used for the prepared media request;
            # no second image/audio encoder invocation.
            count = sum(
                p.get("type") == "image_url"
                for m in messages
                for p in (
                    m.get("content") if isinstance(m.get("content"), list) else []
                )
                if isinstance(p, dict)
            )
            prompt = self._apply_vlm_template_with_cache(
                messages,
                enable_thinking=enable_thinking,
                max_images=count or None,
                template_extra=template_extra,
            )
            shadow = self._apply_vlm_template_with_cache(
                trim_safe_shadow(plan["messages"], plan["markers"]),
                enable_thinking=enable_thinking,
                max_images=count or None,
                template_extra=template_extra,
            )
            rendered_ids = self._tokenizer.encode(prompt, add_special_tokens=False)
        try:
            points = rendered_boundaries(
                prompt,
                shadow,
                plan["markers"],
                self._tokenizer,
                rendered_ids,
                tools=(template_extra or {}).get("tools"),
                tool_controls=plan["tools"],
                marker_ends=plan.get("marker_ends"),
                selection=plan,
            )
        except ValueError as exc:
            # cache_control / prompt_cache_breakpoint is a hint (Anthropic never fails a request over it): a chat
            # template that drops or repeats a marker (Qwen removes the reasoning of earlier turns, so a marker on a
            # thinking block vanishes) means no explicit checkpoint, not a failed turn.
            logger.warning(
                "explicit cache breakpoints ignored, serving without them: %s", exc
            )
            fallbacks.record("cache_breakpoints_dropped", lambda exc=exc: str(exc))
            return None
        minimum = 0
        if prompt_kwargs is not None:
            from .media_ids import media_token_ids
            from .prompt_caching import image_token_wrappers

            try:
                media = media_token_ids(self._model)
                wrappers = image_token_wrappers(getattr(self, "_processor", None))
                lookup = expanded_boundaries(
                    rendered_ids,
                    ids,
                    [(n, 0) for n in points["lookup_points"]],
                    media,
                    wrappers,
                )
                points = {
                    k: expanded_boundaries(rendered_ids, ids, value, media, wrappers)
                    for k, value in points.items()
                    if k != "lookup_points"
                }
                points["lookup_points"] = [n for n, _ in lookup]
                from mlx_vlm.apc import media_safe_prefix_min

                minimum = media_safe_prefix_min(ids, media)
                # Earlier system/text endpoints may precede a later image.
                # The upstream restore contract requires a text-only suffix;
                # keep safe endpoints instead of failing an otherwise valid turn.
                for key in ("points", "writes"):
                    points[key] = [
                        (n, ttl) for n, ttl in points[key] if minimum <= n < len(ids)
                    ]
                points["lookup_points"] = [
                    n for n in points["lookup_points"] if minimum <= n < len(ids)
                ]
            except ValueError as exc:
                logger.warning("explicit media cache breakpoints ignored: %s", exc)
                fallbacks.record("cache_breakpoints_dropped", lambda exc=exc: str(exc))
                return None
        manager = getattr(self, "_apc_backend", None)
        alignment = getattr(manager, "prefill_alignment", 0)
        if prompt_kwargs is None and plan.get("protocol") != "openai":
            # Anthropic breakpoints sit on content blocks, so the last one can end well before the prompt
            # (the first turn's task text follows Claude Code's last marker). The prompt's own tail is what
            # the next turn of an append-only conversation shares, so it is always a checkpoint too.
            guard = int(getattr(manager, "exact_cache_guard_tokens", 1) or 1)
            tail = len(ids) - guard
            plan["tail"] = tail
            if tail > minimum and tail not in {n for n, _ in points["writes"]}:
                points["points"] = sorted({*points["points"], (tail, 300)})
                points["writes"] = sorted({*points["writes"], (tail, 300)})
                points["lookup_points"] = sorted({*points["lookup_points"], tail})
        if alignment:
            from .prompt_caching import align_prefill_plan

            points = align_prefill_plan(
                points,
                alignment,
                maximum=len(ids) - manager.exact_cache_guard_tokens,
                minimum=minimum,
            )
        plan.update(points)
        if plan.get("tail"):
            plan["tail"] = (
                plan["tail"] // alignment * alignment if alignment else plan["tail"]
            )
        plan["resolved"] = True
        logger.info("Prompt cache rendered token boundaries: %s", plan["points"])
        return plan

    def _runner_kwargs(self, **params) -> dict:
        kwargs = params.pop("kwargs")
        js = kwargs.get("json_schema")
        if js is None:
            js = kwargs.get("grammar")
        # reasoning_effort never becomes a token cap (user 2026-11-09): a template that
        # declares it receives it (_template_effort_extra); one that does not ignores it.
        tb = params.pop("thinking_budget", None)
        return dict(
            params,
            prompt_logprobs=kwargs.get("prompt_logprobs"),
            frequency_penalty=kwargs.get("frequency_penalty", 0.0) or 0.0,
            presence_penalty=kwargs.get("presence_penalty", 0.0) or 0.0,
            logit_bias=kwargs.get("logit_bias"),
            logits_processors=kwargs.get("logits_processors") or None,
            lora_adapter=kwargs.get("lora_adapter") or None,
            json_schema=js,
            thinking_budget=tb,
            min_tokens=int(kwargs.get("min_tokens") or 0),
            ignore_eos=bool(kwargs.get("ignore_eos")),
            suppress_tokens=kwargs.get("suppress_tokens"),
            top_n_sigma=float(kwargs.get("top_n_sigma") or 0.0),
            xtc_probability=float(kwargs.get("xtc_probability") or 0.0),
            xtc_threshold=float(kwargs.get("xtc_threshold") or 0.0),
            typical_p=float(kwargs.get("typical_p") or 1.0),
            mirostat=int(kwargs.get("mirostat") or 0),
            mirostat_tau=float(5.0 if kwargs.get("mirostat_tau") is None else kwargs["mirostat_tau"]),
            mirostat_eta=float(0.1 if kwargs.get("mirostat_eta") is None else kwargs["mirostat_eta"]),
            dry_multiplier=float(kwargs.get("dry_multiplier") or 0.0),
            dry_base=float(1.75 if kwargs.get("dry_base") is None else kwargs["dry_base"]),
            dry_allowed_length=int(2 if kwargs.get("dry_allowed_length") is None else kwargs["dry_allowed_length"]),
            dry_sequence_breakers=kwargs.get("dry_sequence_breakers"),
            spec_decode=bool(kwargs.get("spec_decode"))
            or bool(settings.get("YUNSHU_NGRAM_DEFAULT"))
            or bool(getattr(self, "_generic_head_default", False)),
            tool_spec=kwargs.get("_tool_spec"),
            tool_recovery_tools=kwargs.get("_tool_recovery_tools"),
        )

    def validate_forced_tools(self, tools, choice, parallel=True):
        from .tool_call_grammar import validate_forced_tools

        validate_forced_tools(self, tools, choice, parallel)

    def _tool_guide(self, spec: dict | None, thinking_open: bool):
        """A ``ToolCallGuide`` for this request's tools (structural-tag constrained
        decoding), or None: no tools, auto choice (only a forced choice is constrained), or a model / tool
        set the grammar cannot cover (the reply is then decoded unconstrained)."""
        if not spec:
            return None
        from . import tool_call_grammar as tcg

        cache = self.__dict__.setdefault("_tool_grammars", {})
        key = tcg.grammar_key(spec["tools"], spec["tool_choice"], spec["parallel"])
        if key not in cache:
            cfg = self._config or {}
            vocab = (cfg.get("text_config") or {}).get("vocab_size") or cfg.get(
                "vocab_size"
            )
            tok = self._tokenizer
            vocab = int(vocab or len(getattr(tok, "_tokenizer", tok)))
            if len(cache) >= 8:
                cache.pop(next(iter(cache)))
            cache[key] = tcg.compile_tool_grammar(
                spec["tools"],
                tok,
                vocab,
                tool_choice=spec["tool_choice"],
                parallel=spec["parallel"],
                stop_ids=self._get_eos_ids(),
            )
        grammar = tcg.require_tool_grammar(cache[key], spec["tool_choice"])
        return grammar.guide(thinking_open=thinking_open) if grammar else None

    def _generate_vlm_runner_text(
        self, input_ids: mx.array, extras: dict | None = None, **params
    ):
        """Non-streaming runner path; returns the legacy 6-tuple."""
        from .batch_runner import RunStats

        stats = RunStats()
        parts: list[str] = []
        finish = None
        thinking = 0
        lps: list[dict] = []
        reasoning: list[str] = []
        for event in self._runner_events(input_ids, stats=stats, **params):
            text, _token, state, finish, thinking, lp = event
            if text:
                (reasoning if state == "reasoning" else parts).append(text)
            if lp is not None:
                lps.append(lp)
        if reasoning:
            # The router splits reasoning from content on the think tags,
            # which the event stream itself never shows.
            parts = ["<think>", *reasoning, "</think>", *parts]
        if extras is not None:
            extras["prompt_logprobs"] = stats.prompt_logprobs
            extras["prompt_tokens"] = stats.prompt_tokens
            extras["stopped_by_stop_sequence"] = stats.stop_string_hit
            extras["matched_stop"] = stats.stop_string
            if params.get("logprobs"):
                extras["logprobs"] = lps
        if finish == "cancel":
            raise asyncio.CancelledError()
        return (
            "".join(parts),
            thinking,
            _completion_count(stats),
            finish in ("stop", "budget"),
            finish == "budget",
            stats.cached_tokens,
        )

    def _stream_vlm_runner_text(
        self, input_ids: mx.array, req_id: str, queue: Any, **params
    ) -> None:
        """Streaming runner path with bounded delivery to the async consumer."""
        from .batch_runner import RunStats

        stats = RunStats()
        cancel_event = params.get("cancel_event")
        put = getattr(queue, "put_blocking", None)

        def deliver(output: RequestOutput) -> bool:
            if put is not None:
                return put(output, cancel_event)
            queue.put_nowait(output)
            return True

        prompt_tokens = len(input_ids)
        first_sent = False
        try:
            for text, token, state, finish, thinking, lp in self._runner_events(
                input_ids, stats=stats, **params
            ):
                reason = {"budget": "stop"}.get(finish, finish)
                if not (text or reason or lp is not None):
                    continue
                # the first token's own event can carry no text (a think tag, a partial
                # character) and the runner can already be past token 1: flag the first
                # event that has a token, once
                first = token is not None and not first_sent
                first_sent = first_sent or token is not None
                ok = deliver(
                    RequestOutput(
                        request_id=req_id,
                        new_text=text,
                        new_token_ids=[token] if token is not None else [],
                        finish_reason=reason,
                        finished=reason is not None,
                        completion_tokens=_completion_count(stats),
                        prompt_tokens=prompt_tokens,
                        cached_tokens=stats.cached_tokens,
                        current_state=state,
                        reasoning_tokens=thinking,
                        ttft_ms=round(stats.first_token_s * 1000, 1) if first else 0.0,
                        prompt_logprobs=stats.prompt_logprobs
                        if not first_sent or first
                        else None,
                        logprobs=[lp] if lp is not None else None,
                        stopped_by_stop_sequence=bool(
                            reason == "stop" and stats.stop_string_hit
                        ),
                        matched_stop=stats.stop_string
                        if reason == "stop" and stats.stop_string_hit
                        else None,
                    )
                )
                if not ok or reason is not None:
                    return
        except Exception as exc:
            exc = metal_oom_refusal(exc) or exc
            _log_stream_failure(exc, req_id, prompt_tokens)
            queue.put_nowait(
                RequestOutput(
                    request_id=req_id,
                    finish_reason="error",
                    finished=True,
                    error=(
                        refusal_text(exc)
                        if isinstance(exc, MemoryAdmissionError)
                        else str(exc)
                    ),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=_completion_count(stats),
                )
            )
        finally:
            logger.debug(
                "batch runner: prompt=%d cached=%d generated=%d apc=%s draft=%s finish=%s",
                prompt_tokens,
                stats.cached_tokens,
                stats.generated,
                stats.used_apc,
                stats.used_draft,
                stats.finish_reason,
            )

    # ── Prompt Formatting ──

    def _build_vlm_messages(
        self,
        messages: list[dict],
        max_images: int | None = None,
        frame_counts: list[int] | None = None,
    ) -> list[dict]:
        """Build messages with image/audio references for processor's chat template.

        Args:
            max_images: If set, limits the number of image placeholders to this
                count.  This must match the actual number of image paths passed
                to the model (after single-image truncation).  Without this,
                the template would contain more image placeholders than actual
                images, causing a mismatch for the arch single_image_only_types.
        """
        # VIDEO : _extract_video_frames appends each video's frames to
        # image_paths and the caller passes max_images=len(image_paths). But this
        # builder previously emitted NO placeholder for video_url/video_file parts, so
        # placeholders < images → mlx_vlm masked_scatter crash ("tokens 0, features N").
        # The extra placeholders needed for frames = max_images − (image_url parts we
        # emit). Pre-count to derive it, then emit them at the FIRST video part (frames
        # are appended after real images, so this keeps the count exact + order sane).
        native_video = self._native_video_for(messages)
        # frames of a video the model takes as images: one image placeholder per frame, where the video part stands
        # (``frame_counts`` per video part in order); without counts they are deferred to the end of the message
        in_place = iter(frame_counts or ())
        place_frames = frame_counts is not None
        _num_img_parts = 0
        _has_video = False
        for _m in messages:
            _c = _m.get("content", "")
            if isinstance(_c, list):
                for _p in _c:
                    if isinstance(_p, dict):
                        if _p.get("type") == "image_url":
                            _num_img_parts += 1
                        elif _p.get("type") in ("video_url", "video_file"):
                            _has_video = True
        _emitted_img = (
            min(_num_img_parts, max_images)
            if max_images is not None
            else _num_img_parts
        )
        _video_ph_total = (
            max(0, max_images - _emitted_img)
            if (
                max_images is not None
                and _has_video
                and not native_video
                and not place_frames
            )
            else 0
        )

        vlm_messages = []
        _image_count = 0
        _video_emitted = False
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                parts = []
                _emit_video_frames_here = False
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "image_url":
                            if max_images is None or _image_count < max_images:
                                parts.append({"type": "image"})
                                _image_count += 1
                            # Skip excess image placeholders beyond max_images
                        elif part.get("type") in ("video_url", "video_file"):
                            # DEFER frame placeholders to the END of this
                            # message instead of emitting them inline at the first
                            # video part. image_paths is [images]+[frames]; emitting
                            # frames mid-stream before a LATER image part put the
                            # placeholders out of order vs pixel_values → the model
                            # grounded on the wrong images. Deferring to the end
                            # matches the [images-then-frames] concat order.
                            if native_video:
                                # the processor's own video placeholder, in place: the
                                # frames reach the model as pixel_values_videos
                                parts.append({"type": "video"})
                            elif place_frames:
                                parts.extend(
                                    {"type": "image"} for _ in range(next(in_place, 0))
                                )
                            elif not _video_emitted:
                                _emit_video_frames_here = True
                        elif (
                            part.get("type") == "input_audio"
                            or part.get("type") == "audio_url"
                        ):
                            parts.append({"type": "audio"})
                        elif part.get("type") == "text":
                            parts.append({"type": "text", "text": part.get("text", "")})
                        if part.get("_yunshu_cache_marker"):
                            parts.append(
                                {"type": "text", "text": part["_yunshu_cache_marker"]}
                            )
                    elif isinstance(part, str):
                        parts.append({"type": "text", "text": part})
                # emit deferred video-frame placeholders at the end of this
                # message's parts, so placeholder order matches image_paths
                # ([real images in doc order] + [video frames]).
                if _emit_video_frames_here:
                    _video_emitted = True
                    for _ in range(_video_ph_total):
                        parts.append({"type": "image"})
                vlm_messages.append({"role": msg.get("role", "user"), "content": parts})
            else:
                vlm_messages.append(
                    {"role": msg.get("role", "user"), "content": str(content)}
                )
        return vlm_messages

    @staticmethod
    def normalize_tool_calls(tool_calls: list) -> list:
        """Tool-call argument JSON strings as dicts (what the chat template iterates); public form of
        ``_normalize_vlm_tool_calls``."""
        return Engine._normalize_vlm_tool_calls(tool_calls)

    @staticmethod
    def _normalize_vlm_tool_calls(tool_calls: list) -> list:
        """Convert tool-call argument JSON strings to dicts so templates that
        iterate argument keys (GLM-4V etc.) don't raise on a string."""
        import json as _json

        patched = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                patched.append(tc)
                continue
            func = tc.get("function")
            if isinstance(func, dict) and (
                func.get("arguments") is None or isinstance(func.get("arguments"), str)
            ):
                try:
                    parsed = _json.loads((func.get("arguments") or "").strip() or "{}")
                except Exception:
                    parsed = {"value": func["arguments"]}
                tc = dict(tc)
                tc["function"] = dict(func)
                tc["function"]["arguments"] = (
                    parsed
                    if isinstance(parsed, dict)
                    else {}
                    if parsed is None
                    else {"value": parsed}
                )
            patched.append(tc)
        return patched

    def _runner_consumers(self):
        """Threads that wait for batched-runner tokens (never MLX work)."""
        pool = getattr(self, "_runner_consumer_pool", None)
        if pool is None:
            pool = self._runner_consumer_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=64, thread_name_prefix="engine-consumer"
            )
        return pool

    def supports_native_tools(self) -> bool:
        """True when the chat template renders a ``tools`` variable itself
        (Qwen3.x: ``<tool_call><function=...><parameter=...>``). The gateway
        then passes tool definitions here instead of injecting a generic tool
        system prompt."""
        return any(
            isinstance(t, str) and "tools" in t
            for t in (
                getattr(self._tokenizer, "chat_template", None),
                getattr(self._processor, "chat_template", None),
            )
        )

    def _request_template_extra(self, kwargs: dict) -> dict | None:
        """Per-request chat-template variables: ``reasoning_effort`` (when the
        template supports it) and native ``tools``. Pops them from ``kwargs``;
        the result is passed explicitly to every template helper and is part
        of their cache keys."""
        extra = dict(self._template_effort_extra(kwargs) or {})
        ctk = kwargs.get("chat_template_kwargs")
        if isinstance(ctk, dict) and ctk.get(answer_now.KEY):
            extra[answer_now.KEY] = ctk[answer_now.KEY]
            # a model trained to always open <think> (Qwen3.5-2B, Flash-Next) opens a second block after the
            # empty one and reasons for the whole budget: the opener is not allowed
            opener = self._reasoning_markers()[0]
            if opener is not None:
                kwargs["suppress_tokens"] = sorted(
                    {*(kwargs.get("suppress_tokens") or []), opener}
                )
        tools = kwargs.pop("tools", None)
        choice = kwargs.pop("tool_choice", None)
        parallel = kwargs.pop("parallel_tool_calls", True)
        if tools:
            extra["tools"] = tools
            kwargs["_tool_recovery_tools"] = tools
            from .structural_tag import is_lazy_constraint
            from .tool_call_grammar import is_forced, normalize_tool_choice

            lazy = is_lazy_constraint(kwargs.get("json_schema"))
            if lazy and is_forced(choice):
                raise ValueError(
                    "structural_tag cannot be combined with forced tool_choice"
                )
            if is_forced(choice):
                choice = normalize_tool_choice(choice)
                if choice != "none":
                    kwargs["_tool_spec"] = {
                        "tools": tools,
                        "tool_choice": choice,
                        "parallel": parallel is not False,
                    }
        return extra or None

    def _template_effort_extra(self, kwargs: dict) -> dict | None:
        """Move ``reasoning_effort`` into the chat template when it supports it.

        Qwen3.8's template takes ``reasoning_effort`` (low / medium / xhigh)
        and changes how the model reasons; mapping it to a thinking-token cap
        instead would keep the model at the template default and cut it off.
        Pops the key from ``kwargs`` so no budget mapping runs afterwards.
        """
        effort = kwargs.get("reasoning_effort")
        if effort is None:
            ctk = kwargs.get("chat_template_kwargs") or {}
            effort = ctk.get("reasoning_effort") if isinstance(ctk, dict) else None
        if effort is None:
            return None
        from .output_limits import THINKING_OFF_EFFORTS

        if str(effort).strip().lower() in THINKING_OFF_EFFORTS:
            kwargs.pop("reasoning_effort", None)  # thinking off, not a template rung
            return None
        supported = getattr(self, "_template_has_effort", None)
        if supported is None:
            texts = [
                getattr(self._tokenizer, "chat_template", None),
                getattr(self._processor, "chat_template", None),
            ]
            supported = any(
                isinstance(t, str) and "reasoning_effort" in t for t in texts
            )
            self._template_has_effort = supported
            from .model_card import reasoning_levels

            self._template_effort_levels = next(
                (
                    lv
                    for t in texts
                    if isinstance(t, str) and (lv := reasoning_levels(t)[0])
                ),
                [],
            )
        if not supported:
            return None
        kwargs.pop("reasoning_effort", None)
        # The template rejects levels it does not list (Qwen3.8 has no "high"): map the
        # OpenAI ladder onto the template's own.
        from .model_card import normalize_effort

        return {
            "reasoning_effort": normalize_effort(
                str(effort), getattr(self, "_template_effort_levels", [])
            )
        }

    def _prepare_template_messages(self, messages: list[dict]) -> list[dict]:
        """Role remap, family adapter and special-token defusing: every text render of a
        conversation (generation, ``/tokenize``, ``/apply-template``) starts here."""
        # The text-only chat path: role
        # normalization, family adapter, and the assistant-prefill gate
        # — without them a `developer`/`function` role or a mid-conversation system message
        # raised in the template and collapsed to the lossy plaintext fallback, and an
        # assistant prefill restarted the answer.
        if any(m.get("role") in ("developer", "function") for m in messages):
            _remapped = []
            for _m in messages:
                _r = _m.get("role")
                if _r in ("developer", "function"):
                    _m = dict(_m)
                    _m["role"] = "system" if _r == "developer" else "tool"
                _remapped.append(_m)
            messages = _remapped
        try:
            from yunshu_engine.message_adapter import adapt_messages

            if registry.traits(self._config.get("model_type")).adapt_messages:
                messages = adapt_messages(messages, self.model_name)
        except Exception:
            logger.debug("VLM message adapter failed", exc_info=True)
        from .text_utils import close_dangling_think

        messages = close_dangling_think(messages)
        messages = neutralize_special_text(messages, getattr(self, "_tokenizer", None))
        return messages

    def _template_messages_clean(self, messages: list[dict]) -> list[dict]:
        """The ``{role, content, tool fields}`` list handed to ``apply_chat_template``."""
        clean = []
        for msg in messages:
            _c = {
                "role": msg.get("role", "user"),
                "content": self._extract_text(msg.get("content", "")),
            }
            # preserve tool-related fields so a VLM + tools conversation
            # (e.g. GLM-4V) keeps prior assistant tool-call turns in the prompt. The
            # old code rebuilt {role, content} ONLY → every tool_call/tool_call_id/
            # name was dropped (tool-use history vanished), and string-form tool args
            # left intact would trip a GLM template's `is not mapping` raise → the
            # whole prompt collapsing to the plaintext fallback. Keep the fields and
            # normalize string args to dicts.
            _tcs = msg.get("tool_calls")
            if isinstance(_tcs, list):
                _c["tool_calls"] = self._normalize_vlm_tool_calls(_tcs)
            if msg.get("tool_call_id"):
                _c["tool_call_id"] = msg["tool_call_id"]
            if msg.get("name"):
                _c["name"] = msg["name"]
            if msg.get("reasoning_content"):
                _c["reasoning_content"] = msg["reasoning_content"]
            clean.append(_c)
        return clean

    def _template_messages(self, messages: list[dict]) -> list[dict]:
        """Exactly the messages generation passes to ``apply_chat_template``."""
        return self._template_messages_clean(self._prepare_template_messages(messages))

    @property
    def tokenizer(self) -> Any:
        """The loaded tokenizer (None before load)."""
        return getattr(self, "_tokenizer", None)

    @property
    def hf_model(self) -> Any:
        """The loaded language-model object (None before load)."""
        return getattr(self, "_model", None)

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

    def count_prompt_tokens(self, messages: list[dict]) -> int:
        """Tokens of ``messages`` rendered through the chat template (0 before the tokenizer loads)."""
        tok = self.tokenizer
        if tok is None:
            return 0
        return len(tok.encode(self._format_prompt(messages)))

    def template_messages(self, messages: list[dict]) -> list[dict]:
        """Public form of ``_template_messages`` (routers must not read the private one)."""
        return self._template_messages(messages)

    def _config_value(self, *keys: str) -> Any:
        """First of ``keys`` found in the checkpoint config, its ``text_config`` or the Thinker's ``text_config``."""
        cfg = getattr(self, "_config", None)
        if not isinstance(cfg, dict):
            return None
        for part in (
            cfg,
            cfg.get("text_config"),
            (cfg.get("thinker_config") or {}).get("text_config"),
        ):
            if isinstance(part, dict):
                for k in keys:
                    if part.get(k) is not None:
                        return part[k]
        return None

    def hidden_size(self) -> int | None:
        """The model's hidden size from its checkpoint config (None when it declares none)."""
        v = self._config_value("hidden_size")
        return int(v) if isinstance(v, int) and v > 0 else None

    def context_limit(self) -> int:
        """The model's context length from its config (0 = unknown)."""
        for key in ("max_position_embeddings", "context_length", "max_seq_len"):
            v = self._config_value(key)
            if isinstance(v, int) and v > 0:
                return v
        return 0

    def _format_prompt(
        self,
        messages: list[dict],
        enable_thinking: bool | None = None,
        template_extra: dict | None = None,
    ) -> str:
        messages = self._prepare_template_messages(messages)

        if self._tokenizer is not None and hasattr(
            self._tokenizer, "apply_chat_template"
        ):
            try:
                clean = self._template_messages_clean(messages)
                # assistant-prefill gate — a trailing assistant
                # message with non-empty STRING content means "continue THIS turn"
                # (Anthropic/OpenAI prefill); add_generation_prompt=True would close the
                # prefill and restart the answer. Use continue_final_message instead,
                # with the retry when the template rejects it (null/tool_calls-only
                # trailing assistant → normal add_generation_prompt).
                _last = clean[-1] if clean else None
                _is_prefill = (
                    _last is not None
                    and _last.get("role") == "assistant"
                    and isinstance(_last.get("content"), str)
                    and _last["content"] != ""
                )
                tpl_kwargs: dict = {"tokenize": False}
                if _is_prefill:
                    tpl_kwargs["continue_final_message"] = True
                else:
                    tpl_kwargs["add_generation_prompt"] = True
                if enable_thinking is not None:
                    tpl_kwargs["enable_thinking"] = enable_thinking
                _extra, _now = answer_now.split(template_extra)
                tpl_kwargs.update(_extra or {})
                try:
                    if _now and not _is_prefill:
                        tok = self._tokenizer
                        return cast(
                            str,
                            answer_now.render(
                                lambda **kw: tok.apply_chat_template(clean, **kw),
                                tpl_kwargs,
                                _now,
                            ),
                        )
                    text = self._tokenizer.apply_chat_template(clean, **tpl_kwargs)
                except (TypeError, ValueError) as e:
                    _es = str(e)
                    if "continue_final_message" in _es:
                        tpl_kwargs.pop("continue_final_message", None)
                        tpl_kwargs["add_generation_prompt"] = False
                        try:
                            text = self._tokenizer.apply_chat_template(
                                clean, **tpl_kwargs
                            )
                        except (TypeError, ValueError) as e2:
                            if "enable_thinking" in str(e2):
                                tpl_kwargs.pop("enable_thinking", None)
                                text = self._tokenizer.apply_chat_template(
                                    clean, **tpl_kwargs
                                )
                            else:
                                raise
                    elif "enable_thinking" in _es:
                        tpl_kwargs.pop("enable_thinking", None)
                        text = self._tokenizer.apply_chat_template(clean, **tpl_kwargs)
                    else:
                        raise
                if text:
                    return cast(str, text)
            except Exception as exc:
                # A model that has a chat template must be prompted with it; a
                # silent plaintext prompt gives the model a format it was never
                # trained on and the caller no hint why answers degrade.
                if getattr(self._tokenizer, "chat_template", None):
                    raise ValueError(f"Chat template failed: {exc}") from exc
                logger.debug("apply_chat_template failed", exc_info=True)

        logger.warning(
            "Model %s has no chat template; using a plain 'Role: text' prompt",
            getattr(self, "model_name", "?"),
        )
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = self._extract_text(msg.get("content", ""))
            parts.append(f"{role.capitalize()}: {content}")
        parts.append("Assistant:")
        return "\n".join(parts)

    def _tokenize_with_cache(
        self,
        messages: list[dict],
        enable_thinking: bool | None = None,
        template_extra: dict | None = None,
    ) -> mx.array:
        """Format prompt and tokenize, using the text prompt cache to skip work.

        Caches the tokenizer.encode() result keyed by a stable hash of the
        message content. On cache hit, skips _format_prompt() + encode().
        """
        cache_key = _VLMTextPromptCache._compute_messages_hash(
            messages,
            enable_thinking,
        )
        if template_extra:
            cache_key = f"{cache_key}|{json.dumps(template_extra, sort_keys=True)}"

        cached_ids = self._text_prompt_cache.get_token_ids(cache_key)
        if cached_ids is not None:
            logger.debug("VLM text prompt cache hit: %d tokens", len(cached_ids))
            return mx.array(cached_ids)

        prompt_text = self._format_prompt(
            messages, enable_thinking=enable_thinking, template_extra=template_extra
        )
        # Avoid double-BOS: prompt_text came from apply_chat_template(tokenize=False),
        # which already injected the literal bos_token for BOS-prepending models
        # (Gemma-3-VL, Llama-3.2-Vision, Pixtral). A bare encode() defaults to
        # add_special_tokens=True → a SECOND BOS into the model input, corrupting
        # the first-token distribution. Mirror the guard in _count_text_tokens /
        # _encode_prompt (sibling-sweep: this third encode site was missed).
        bos = getattr(self._tokenizer, "bos_token", None)
        _add_special = not (
            isinstance(bos, str) and bos and prompt_text.startswith(bos)
        )
        # Exact reuse of the tokens of an earlier prompt's prefix ending at a
        # non-normalized <|im_end|> (multi-turn follow-ups); full encode otherwise.
        token_ids = self._text_prompt_cache.prefix_tokens.encode(
            self._tokenizer, prompt_text, add_special_tokens=_add_special
        )

        self._text_prompt_cache.put_token_ids(cache_key, token_ids)
        logger.debug("VLM text prompt cache miss: tokenized %d tokens", len(token_ids))
        return mx.array(token_ids)

    def _apply_vlm_template_with_cache(
        self,
        messages: list[dict],
        enable_thinking: bool | None = None,
        num_audios: int = 0,
        max_images: int | None = None,
        template_extra: dict | None = None,
        frame_counts: list[int] | None = None,
    ) -> str:
        """Apply VLM processor chat template with caching.

        Caches the _processor.apply_chat_template() result for the VLM vision
        path. On cache hit, skips the template application entirely.

        Args:
            max_images: Limits image placeholders in the template to match the
                actual number of image paths that will be passed to the model.
                Critical for the arch single_image_only_types where _extract_images()
                truncates to 1 image but messages may contain multiple image_url
                entries.
        """
        # Build cache key from messages + template kwargs
        key_parts = [json.dumps(messages, sort_keys=True, ensure_ascii=False)]
        if enable_thinking is not None:
            key_parts.append(f"thinking={enable_thinking}")
        if num_audios > 0:
            key_parts.append(f"audios={num_audios}")
        if max_images is not None:
            key_parts.append(f"max_images={max_images}")
        if frame_counts:
            key_parts.append(f"frames={frame_counts}")
        extra = template_extra or {}
        if extra:
            key_parts.append(json.dumps(extra, sort_keys=True))
        cache_key = hashlib.blake2b(
            "|".join(key_parts).encode(),
            digest_size=16,
        ).hexdigest()

        cached = self._text_prompt_cache.get_template_text(cache_key)
        if cached is not None:
            logger.debug("VLM template cache hit: %d chars", len(cached))
            return cached

        # The text path runs the family adapter (Qwen's template rejects a system message
        # after the first: coding agents send per-turn notes mid-conversation); the vision
        # path used to skip it, so any agent turn carrying an image failed in the template.
        try:
            from yunshu_engine.message_adapter import adapt_messages

            messages = adapt_messages(messages, self.model_name)
        except Exception:
            logger.debug("VLM message adapter failed", exc_info=True)
        messages = neutralize_special_text(messages, getattr(self, "_tokenizer", None))
        vlm_messages = self._build_vlm_messages(
            messages, max_images=max_images, frame_counts=frame_counts
        )
        tpl_kwargs: dict = {"tokenize": False, "add_generation_prompt": True}
        if enable_thinking is not None:
            tpl_kwargs["enable_thinking"] = enable_thinking
        if num_audios > 0:
            tpl_kwargs["num_audios"] = num_audios
        rest, now = answer_now.split(extra)
        tpl_kwargs.update(rest or {})

        try:
            try:
                if now:
                    proc: Any = self._processor
                    template_text = answer_now.render(
                        lambda **kw: proc.apply_chat_template(vlm_messages, **kw),
                        tpl_kwargs,
                        now,
                    )
                    self._text_prompt_cache.put_template_text(cache_key, template_text)
                    return cast(str, template_text)
                template_text = self._processor.apply_chat_template(
                    vlm_messages,
                    **tpl_kwargs,
                )
            except TypeError as e:
                # Gemma4Processor counts the audio parts and passes num_audios itself: a second
                # num_audios is a TypeError (every audio request was a 500). Retry without ours.
                if "num_audios" not in str(e) or "num_audios" not in tpl_kwargs:
                    raise
                tpl_kwargs.pop("num_audios")
                processor: Any = self._processor
                template_text = processor.apply_chat_template(
                    vlm_messages,
                    **tpl_kwargs,
                )
        except (ValueError, AttributeError) as e:
            # Some omni processors (e.g. NVIDIA Nemotron-Omni) ship no chat
            # template on the PROCESSOR — it lives on the tokenizer instead. The
            # text path already uses the tokenizer template successfully; reuse it
            # here so the vision/audio path doesn't hard-fail. num_audios/num_images
            # kwargs may be processor-only, so drop them for the tokenizer call.
            if not (
                hasattr(self, "_tokenizer")
                and getattr(self._tokenizer, "chat_template", None)
            ):
                raise
            logger.info(
                "Processor lacks a chat template (%s); falling back to the "
                "tokenizer chat template for the VLM multimodal path.",
                str(e)[:80],
            )
            tok_kwargs = {"tokenize": False, "add_generation_prompt": True}
            if enable_thinking is not None:
                tok_kwargs["enable_thinking"] = enable_thinking
            tok_kwargs.update(extra or {})
            template_text = self._tokenizer.apply_chat_template(
                vlm_messages,
                **tok_kwargs,
            )

        self._text_prompt_cache.put_template_text(cache_key, template_text)
        logger.debug(
            "VLM template cache miss: applied template (%d chars)", len(template_text)
        )
        return cast(str, template_text)

    @staticmethod
    def _extract_text(content) -> str:
        if isinstance(content, str):
            return content
        if (
            content is None
        ):  # an assistant tool-call turn: str(None) would render the word "None"
            return ""
        if isinstance(content, list):
            texts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif isinstance(part, str):
                    texts.append(part)
            # Chat/Responses normally flatten text-only blocks with newlines.
            # Cache markers retain the parts; preserve that exact input text.
            separator = (
                "\n"
                if any(
                    isinstance(p, dict) and p.get("prompt_cache_breakpoint")
                    for p in content
                )
                else " "
            )
            return separator.join(texts)
        return str(content)

    # ── Image Extraction ──

    async def _extract_images(self, messages: list[dict]) -> list[str]:
        paths = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        # defensive — image_url may be the canonical {"url":…}
                        # object OR the OpenAI bare-string variant. .get("url") on a str
                        # raised AttributeError → 500; the gateway normalizes this now, but
                        # guard here too (other callers feed the engine directly).
                        _iu = part.get("image_url", {})
                        url = (
                            _iu.get("url", "")
                            if isinstance(_iu, dict)
                            else (_iu if isinstance(_iu, str) else "")
                        )
                        if url.startswith("data:image"):
                            paths.append(await self._save_base64_image(url))
                        elif url.startswith(("http://", "https://")):
                            paths.append(await self._download_image(url))
                        elif url.startswith("file://"):
                            # A requested image that can't be loaded must FAIL the
                            # request (matching the data:/http: branches, which raise
                            # on failure) — NOT be silently dropped, which would make
                            # the VLM confidently answer about an image it never saw.
                            file_path = confine_local_media(
                                url[7:]
                            )  # raises ValueError if blocked
                            if not os.path.exists(file_path):
                                raise ValueError(
                                    f"image file:// path does not exist: {file_path}"
                                )
                            paths.append(file_path)
                        elif url and os.path.exists(url):
                            # bare-path access is gated by YUNSHU_MEDIA_DIR.
                            paths.append(confine_local_media(url))  # raises if blocked
                        else:
                            # an image_url routed to the VLM that resolves to
                            # NOTHING — empty url, a non-image data: mime
                            # (data:application/...), or an unknown scheme — must fail
                            # loud, not be silently dropped. A silent drop both makes the
                            # model hallucinate about an image it never saw AND shifts the
                            # surviving placeholders to the wrong positions in document
                            # order (it grounds image B's pixels at image A's text slot).
                            raise ValueError(
                                f"unsupported or unloadable image_url: {url!r}"
                            )
        # Validate: some models only support single image input
        if len(paths) > 1 and self._config:
            model_type = self._config.get("model_type", "")
            if model_type in registry.collect("single_image_only_types"):
                logger.warning(
                    f"Model type '{model_type}' only supports single image, "
                    f"got {len(paths)} — using first image only"
                )
                paths = paths[:1]
        return paths

    # ── Image Hash ──

    # ── Audio Extraction ──

    def _audio_arg(self, audio_paths: list[str]):
        """Convert audio file PATHS into loaded float32 sample arrays.

        mlx_vlm's `process_inputs` passes the `audio` argument straight to the
        model processor without loading it, so handing it a path string makes
        Qwen3-Omni (and other audio VLMs) try to treat the path as samples →
        "could not convert string to float: '/…/tmp.wav'". We must pre-load the
        path into an ndarray via mlx_vlm.load_audio at the model's sample rate.
        (2nd-pass live fix.)

        Always returns a LIST of arrays — even for a single audio. mlx_vlm's
        stream_generate does ``audio = audio or None``, which raises "truth value
        of an array is ambiguous" on a bare multi-element ndarray (hit on NVIDIA
        Nemotron-Omni). A list is truthy regardless of contents, and the
        multi-audio path already returned a list, so single-element-list is the
        uniform, processor-friendly form (verified: Nemotron-Omni then perceives
        the audio instead of reporting "no auditory input").
        """
        from mlx_vlm.utils import load_audio

        sr = 16000
        fe = getattr(self._processor, "feature_extractor", None)
        if fe is not None and getattr(fe, "sampling_rate", None):
            sr = int(fe.sampling_rate)
        elif getattr(self._processor, "audio_sampling_rate", None):
            # Some omni-input processors (e.g. NVIDIA nemotron_h_nano_omni) store
            # the audio rate directly on the processor, not under feature_extractor.
            sr = int(self._processor.audio_sampling_rate)
        return [load_audio(p, sr) for p in audio_paths]

    async def _extract_audio(self, messages: list[dict]) -> list[str]:
        """Extract audio file paths from OpenAI-format message content parts.

        Supports:
        - {"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}
        - {"type": "audio_url", "audio_url": {"url": "file://..."}}
        """
        paths = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type", "")
                    if ptype == "input_audio":
                        ia = part.get("input_audio", {})
                        data = ia.get("data")
                        fmt = ia.get("format", "wav")
                        if data:
                            paths.append(await self._save_base64_audio(data, fmt))
                        else:
                            # fail-loud (see file:// note below). An input_audio
                            # part with no data was routed here but would be silently
                            # dropped → placeholder/feature desync → masked_scatter crash.
                            raise ValueError("input_audio content part has no 'data'")
                    elif ptype == "audio_url":
                        url = part.get("audio_url", {}).get("url", "")
                        if url.startswith("data:audio"):
                            if "," not in url:
                                raise ValueError(
                                    "malformed data:audio URL (no payload separator)"
                                )
                            header, data = url.split(",", 1)
                            # a subtype-less data:audio URL (data:audio;base64,… or
                            # data:audio,…) has no '/' in the header, so header.split("/")[1]
                            # raised IndexError → opaque 500. Default the format (fixed
                            # this on the image sibling but not here). Mirror that.
                            _hp = header.split("/", 1)
                            fmt = _hp[1].split(";")[0] if len(_hp) > 1 else "wav"
                            paths.append(await self._save_base64_audio(data, fmt))
                        elif url.startswith("file://"):
                            # a requested audio that can't be loaded must
                            # FAIL the request, not be silently dropped. _build_vlm_messages
                            # emits one {"type":"audio"} placeholder PER audio part
                            # unconditionally, so dropping a part here desyncs the
                            # placeholder/feature counts → mlx_vlm masked_scatter crash
                            # ("tokens N, features N-1"). Mirror the image file:// branch.
                            path = confine_local_media(
                                url[7:]
                            )  # raises ValueError if blocked
                            if not os.path.exists(path):
                                raise ValueError(
                                    f"audio file:// path does not exist: {path}"
                                )
                            paths.append(path)
                        elif os.path.exists(url):
                            paths.append(confine_local_media(url))  # raises if blocked
                        else:
                            # http(s):// audio download is not supported and an
                            # empty/unknown-scheme audio_url must not be silently dropped
                            # (the desync the file:// branch above guards against —
                            # but only for file://). Fail loud for the sibling schemes.
                            raise ValueError(
                                f"unsupported or unloadable audio_url: {url!r}"
                            )
        return paths

    async def _save_base64_audio(self, data: str, fmt: str = "wav") -> str:
        # normalize the MIME subtype to a canonical file extension BEFORE the
        # allowlist. The decode path (mlx_audio → miniaudio.get_file_info) dispatches on
        # the file SUFFIX, so a data:audio/mpeg URL (fmt="mpeg") that fell through to the
        # ".wav" fallback wrote MP3 bytes into a .wav file → miniaudio DecodeError → the
        # audio was lost for the single most common compressed format. (PIL/ffmpeg sniff
        # content, so image/video are unaffected — only this path trusts the suffix.)
        _AUDIO_MIME_TO_EXT = {
            "mpeg": "mp3",
            "mpeg3": "mp3",
            "x-mpeg": "mp3",
            "mp3": "mp3",
            "wav": "wav",
            "wave": "wav",
            "x-wav": "wav",
            "vnd.wave": "wav",
            "vnd.wav": "wav",
            "flac": "flac",
            "x-flac": "flac",
            "ogg": "ogg",
            "x-ogg": "ogg",
            "vorbis": "ogg",
            "pcm": "pcm",
            "l16": "pcm",
        }
        _norm = _AUDIO_MIME_TO_EXT.get(
            (fmt or "").lower().strip(), (fmt or "").lower().strip()
        )
        ext = _norm if _norm in ("wav", "mp3", "ogg", "flac", "pcm") else "wav"
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 — file must outlive function; cleanup via _temp_files registry
            suffix=f".{ext}", dir=private_media_dir(), delete=False
        )
        self._register_temp_file(tmp.name)  # a cancelled await still cleans up

        def _sync_decode_write() -> None:
            # MB-size base64 decode + write blocks event loop;
            # move to executor.
            try:
                tmp.write(base64.b64decode(data))
                tmp.close()
            except Exception:
                tmp.close()
                with contextlib.suppress(OSError):
                    os.unlink(tmp.name)
                raise

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _sync_decode_write)
        return tmp.name

    async def _save_base64_image(self, data_url: str) -> str:
        if "," not in data_url:
            raise ValueError("malformed data: URL (no base64 payload separator)")
        header, data = data_url.split(",", 1)
        # a subtype-less data URL (e.g. `data:image;base64,...`) has no `/` in the
        # header, so header.split("/")[1] raised IndexError → a generic 500 instead of a clean
        # client error. Default the extension when the MIME subtype is absent.
        _mime = header.split("/", 1)
        ext = _mime[1].split(";")[0] if len(_mime) > 1 else "png"
        ext = ext if ext in ("png", "jpg", "jpeg", "webp", "gif") else "png"
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 — file must outlive function; cleanup via _temp_files registry
            suffix=f".{ext}", dir=private_media_dir(), delete=False
        )
        self._register_temp_file(tmp.name)  # a cancelled await still cleans up

        def _sync_decode_write() -> None:
            # offload sync I/O off the event loop.
            try:
                tmp.write(base64.b64decode(data))
                tmp.close()
            except Exception:
                tmp.close()
                with contextlib.suppress(OSError):
                    os.unlink(tmp.name)
                raise

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _sync_decode_write)
        return tmp.name

    async def _download_video(self, url: str) -> str:
        """Bounded, DNS-pinned HTTP video fetch; redirects pass the same SSRF guard."""
        await _resolve_media_target(url)
        from urllib.parse import urlsplit

        ext = Path(urlsplit(url).path).suffix.lower()
        if ext not in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
            ext = ".mp4"
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115
            suffix=ext, dir=private_media_dir(), delete=False
        )
        tmp.close()
        self._register_temp_file(tmp.name)
        try:
            await netguard.download_to_file(
                url,
                tmp.name,
                max_bytes=settings.get("YUNSHU_MEDIA_MAX_VIDEO_BYTES"),
                timeout=60,
                allow_private=False,
                verify=True,
                headers={"User-Agent": "Yunshu/1.0"},
            )
        except Exception as exc:
            raise ValueError(f"Cannot download video: {exc}") from exc
        return tmp.name

    async def _download_image(self, url: str) -> str:
        """Download an image from HTTP/HTTPS URL to a temp file."""

        # SSRF validation up front (the download re-resolves, checks and pins every hop)
        await _resolve_media_target(url)

        ext = url.rsplit(".", 1)[-1].lower() if "." in url.split("?")[0] else "png"
        ext = ext if ext in ("png", "jpg", "jpeg", "webp", "gif") else "png"

        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 — file must outlive function; cleanup via _temp_files registry
            suffix=f".{ext}", dir=private_media_dir(), delete=False
        )
        tmp.close()  # Close FD immediately — urlretrieve writes by path, not handle
        # Register temp file eagerly so cleanup happens even if download fails
        self._register_temp_file(tmp.name)

        # httpx through netguard.download_to_file: DNS resolved once per hop, checked and
        # pinned (Host/SNI keep the name), redirects re-checked, one total deadline, and a byte
        # cap enforced up front (Content-Length) and while streaming. "size limit" in the message
        # lets the outer handler skip the insecure-SSL retry (no re-download).
        async def _download(verify: bool) -> None:
            await netguard.download_to_file(
                url,
                tmp.name,
                max_bytes=settings.get("YUNSHU_MEDIA_MAX_IMAGE_BYTES"),
                timeout=30,
                allow_private=False,
                verify=verify,
                headers={"User-Agent": "Yunshu/1.0"},
            )

        try:
            await _download(True)
        except Exception as e:
            # a size-limit violation is final — don't fall through to the insecure-
            # SSL retry (which would re-download the oversized body). Map straight to a clean
            # error (→ 400/413 at the gateway).
            if "size limit" in str(e):
                logger.warning(f"Rejected oversized remote image from {url}: {e}")
                raise ValueError(str(e)) from e
            if "SSRF blocked" in str(e):
                raise ValueError(str(e)) from e
            # Insecure SSL fallback is a MITM vector — only enable when the
            # operator explicitly opts in via YUNSHU_MEDIA_INSECURE_SSL=true.
            _insecure_ok = settings.get_bool("YUNSHU_MEDIA_INSECURE_SSL")
            if not _insecure_ok:
                logger.warning(f"Failed to download image from {url}: {e}")
                raise ValueError(f"Cannot download image: {e}") from e
            logger.warning(
                "image download SSL verification failed; retrying with verification "
                "disabled because YUNSHU_MEDIA_INSECURE_SSL is set (insecure)"
            )
            try:
                await _download(False)
            except Exception as e2:
                logger.warning(f"Failed to download image from {url}: {e2}")
                raise ValueError(f"Cannot download image: {e2}") from e2
        return tmp.name

    def _register_temp_file(self, path: str) -> None:
        """Register a temp file/dir for cleanup: into the global registry (stop() sweep)
        AND the current request's ContextVar list (identity-exact per-request cleanup)."""
        with self._temp_files_lock:
            if self._temp_files is None:
                self._temp_files = []
            self._temp_files.append(path)
        _rl = _request_temp_files.get()
        if _rl is not None:
            _rl.append(path)

    def _cleanup_temp_files(self, files: list[str] | None = None) -> None:
        if files is not None:
            targets = files
        else:
            with self._temp_files_lock:
                targets = list(self._temp_files or [])
                self._temp_files = []
        if targets:
            for path in targets:
                try:
                    if os.path.isdir(path):
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        os.unlink(path)
                except OSError:
                    pass
            targets.clear()

    # ── Video Frame Extraction ──

    async def _extract_video_frames(
        self,
        messages: list[dict],
        fps: float = 1.0,
        max_frames: int = 8,
    ) -> list[str]:
        """Extract video frames from message content parts and return image paths.

        Supports:
        - {"type": "video_url", "video_url": {"url": "file://..."}}  (local file)
        - {"type": "video_url", "video_url": {"url": "data:video/..."}}  (base64)
        - {"type": "video_file", "video_file": {"file_id": "/path/to/video.mp4"}}

        Frames are extracted with OpenCV at the given fps, up to max_frames.
        """
        groups = await self._video_frame_groups(messages, fps, max_frames)
        return [f for g in groups for f in g]

    async def _video_frame_groups(
        self, messages: list[dict], fps: float = 1.0, max_frames: int = 8
    ) -> list[list[str]]:
        """Frame image paths of each video part, in document order; at most ``max_frames`` frames in all (a later
        video is cut first)."""
        groups: list[list[str]] = []
        room = max_frames
        for vp in await self._video_file_paths(messages):
            frames = await self._extract_frames_from_file(
                vp, fps=fps, max_frames=max_frames
            )
            groups.append(frames[: max(room, 0)])
            room -= len(groups[-1])
        return groups

    async def _video_file_paths(self, messages: list[dict]) -> list[str]:
        """Local files of every video part in ``messages`` (data: URLs and downloads become temp files)."""
        video_paths: list[str] = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    # a REFERENCED video that can't be loaded must FAIL LOUD, not
                    # be silently dropped. Silently dropping it (the old behaviour for http
                    # video_url, and for rejected/nonexistent file://, bare-path, and
                    # file_id) made the model answer about a video it never saw — the exact
                    # hallucinate-on-silent-media-drop class that image+audio
                    # already guard against; video was the lone un-propagated sibling.
                    if part.get("type") == "video_url":
                        url = part.get("video_url", {}).get("url", "")
                        if url.startswith("data:video"):
                            # sibling: a subtype-less data:video URL
                            # (data:video;base64,… or data:video,…) has no '/' in the
                            # header, so header.split("/")[1] raised IndexError — and
                            # unlike the image/audio paths this becomes an UNCAUGHT
                            # IndexError (not a ValueError) at the gateway → opaque 500
                            # instead of a clean 400. Guard the comma + subtype split
                            # the same way fixed the image/audio siblings.
                            if "," not in url:
                                raise ValueError(
                                    "malformed data:video URL (no payload separator)"
                                )
                            header, data = url.split(",", 1)
                            _hp = header.split("/", 1)
                            ext = _hp[1].split(";")[0] if len(_hp) > 1 else "mp4"
                            ext = (
                                ext
                                if ext in ("mp4", "webm", "avi", "mov", "mkv")
                                else "mp4"
                            )
                            path = await self._save_base64_file(data, ext)
                            video_paths.append(path)
                        elif url.startswith("file://"):
                            path = confine_local_media(url[7:])  # raises on traversal
                            if not os.path.exists(path):
                                raise ValueError(f"video file not found: {url}")
                            video_paths.append(path)
                        elif url.startswith(("http://", "https://")):
                            path = await self._download_video(url)
                            video_paths.append(path)
                        elif url:
                            path = confine_local_media(url)  # raises on traversal
                            if not os.path.exists(path):
                                raise ValueError(f"video file not found: {url}")
                            video_paths.append(path)
                        else:
                            raise ValueError(
                                "video_url part present but its url is empty"
                            )
                    elif part.get("type") == "video_file":
                        fid = part.get("video_file", {}).get("file_id", "")
                        # SECURITY: contain to YUNSHU_MEDIA_DIR like every
                        # sibling media branch. Without this, file_id="/etc/passwd"
                        # (an absolute host path) bypassed the containment the
                        # video_url/file:// branches enforce → arbitrary file read.
                        if not fid:
                            raise ValueError(
                                "video_file part present but file_id is empty"
                            )
                        _vp = confine_local_media(fid)  # raises on traversal
                        if not os.path.exists(_vp):
                            raise ValueError(f"video file not found: {fid}")
                        video_paths.append(_vp)
        return video_paths

    @property
    def _video_native(self) -> bool:
        """Whether the processor takes whole videos (``pixel_values_videos`` + ``video_grid_thw``): the model has a
        video placeholder token and the processor a video processor. Other models get frames as images."""
        proc, model = getattr(self, "_processor", None), getattr(self, "_model", None)
        if (
            proc is None
            or model is None
            or getattr(proc, "video_processor", None) is None
        ):
            return False
        cfg = getattr(model, "config", None)
        return any(
            getattr(cfg, name, None) is not None
            for name in ("video_token_index", "video_token_id")
        )

    def _native_video_for(self, messages: list[dict]) -> bool:
        """Whether ``messages``' videos go to the processor as videos. The model's embedding step takes one pixel
        stream (images or videos), so a request mixing images with a video keeps the video as frames."""
        if not self._video_native:
            return False
        has_video = has_image = False
        for m in messages:
            c = m.get("content")
            for p in c if isinstance(c, list) else ():
                kind = p.get("type") if isinstance(p, dict) else None
                has_video = has_video or kind in ("video_url", "video_file")
                has_image = has_image or kind == "image_url"
        return has_video and not has_image

    async def _resolve_videos(
        self, messages: list[dict], image_paths: list[str]
    ) -> list:
        """The request's videos. A natively supported video is decoded off the MLX thread into frames + metadata
        (a list of ``LoadedVideo``); any other video is turned into frame images appended to ``image_paths``
        (which then returns an empty list)."""
        if not self._native_video_for(messages):
            groups = await self._video_frame_groups(messages)
            if not groups:
                return []
            fallbacks.record(
                "video_frames_as_images",
                "the request mixes images with a video"
                if self._video_native
                else "this model's processor takes no whole videos",
            )
            # the frames go where their video part stands, among the images, in document order: the media then
            # precedes the text after it, so a repeated prompt hits the prefix cache
            images, frames = iter(list(image_paths)), iter(groups)
            merged: list[str] = []
            for msg in messages:
                content = msg.get("content")
                for part in content if isinstance(content, list) else ():
                    kind = part.get("type") if isinstance(part, dict) else None
                    if kind == "image_url":
                        path = next(images, None)
                        if path is not None:
                            merged.append(path)
                    elif kind in ("video_url", "video_file"):
                        merged.extend(next(frames, []))
            image_paths[:] = merged
            return [FrameGroup(len(g)) for g in groups]
        paths = await self._video_file_paths(messages)
        loop = asyncio.get_running_loop()
        loaded = [
            await loop.run_in_executor(None, load_video_file, self._processor, p)
            for p in paths
        ]
        engagement.count("video_native", len(loaded))
        return loaded

    async def _extract_frames_from_file(
        self,
        video_path: str,
        fps: float = 1.0,
        max_frames: int = 8,
    ) -> list[str]:
        """Extract up to `max_frames` JPEG frames, about `fps` per second, from a video file (OpenCV)."""
        tmpdir = tempfile.mkdtemp(prefix="yunshu_video_", dir=private_media_dir())
        # LEAK fix: eager-register tmpdir into _temp_files BEFORE
        # the await call so asyncio.CancelledError from a client disconnect
        # mid-extract doesn't orphan a directory full of frames on disk.
        self._register_temp_file(tmpdir)
        loop = asyncio.get_running_loop()

        def _frames() -> list[str]:
            return sorted(
                os.path.join(tmpdir, f)
                for f in os.listdir(tmpdir)
                if f.startswith("frame_") and f.endswith(".jpg")
            )

        await loop.run_in_executor(
            None, self._opencv_frames, video_path, tmpdir, fps, max_frames
        )
        frames = _frames()
        if not frames:
            import shutil

            shutil.rmtree(tmpdir, ignore_errors=True)
            # fail loud like every media input: a video the model never saw must not be answered
            raise ValueError(
                "could not read any frames from the video (check the file)"
            )
        # tmpdir was already eagerly registered above; don't append it a
        # second time (was a double entry in _temp_files).
        return frames

    @staticmethod
    def _opencv_frames(
        video_path: str, tmpdir: str, fps: float, max_frames: int
    ) -> None:
        """Write up to `max_frames` JPEG frames, about `fps` per second, with OpenCV."""
        try:
            import cv2
        except ImportError:
            return
        cap = cv2.VideoCapture(video_path)
        try:
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            step = max(1, round(src_fps / fps)) if src_fps > 0 and fps > 0 else 1
            i = written = 0
            while written < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % step == 0:
                    written += 1
                    cv2.imwrite(os.path.join(tmpdir, f"frame_{written:04d}.jpg"), frame)
                i += 1
        finally:
            cap.release()

    async def _save_base64_file(self, data: str, ext: str = "mp4") -> str:
        """Save base64-encoded data to a temp file."""
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 — file must outlive function; cleanup via _temp_files registry
            suffix=f".{ext}", dir=private_media_dir(), delete=False
        )
        self._register_temp_file(tmp.name)  # a cancelled await still cleans up

        def _sync_decode_write() -> None:
            # offload sync decode+write off the event loop.
            try:
                tmp.write(base64.b64decode(data))
                tmp.close()
            except Exception:
                tmp.close()
                with contextlib.suppress(OSError):
                    os.unlink(tmp.name)
                raise

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _sync_decode_write)
        return tmp.name

    # ── Helpers ──

    def _get_eos_ids(self) -> list[int]:
        """Tokenizer EOS plus generation_config / config eos_token_id (Gemma-4
        ends turns with <turn|>, which only generation_config lists)."""
        cached = getattr(self, "_eos_ids_cache", None)
        if cached is not None:
            return cast(list[int], cached)
        from .text_utils import get_eos_token_ids

        ids = set(get_eos_token_ids(getattr(self, "_tokenizer", None)))
        sources = [getattr(self, "_config", None) or {}]
        with contextlib.suppress(Exception):
            path = Path(getattr(self, "_model_path", "")) / "generation_config.json"
            if path.exists():
                sources.append(json.loads(path.read_text()))
        for src in sources:
            for cfg in (src, src.get("text_config") or {}):
                eid = cfg.get("eos_token_id") if isinstance(cfg, dict) else None
                if isinstance(eid, int):
                    ids.add(eid)
                elif isinstance(eid, list):
                    ids.update(i for i in eid if isinstance(i, int))
        self._eos_ids_cache = sorted(ids)
        return self._eos_ids_cache

    def _generation_suppress_ids(self) -> list[int]:
        """``suppress_tokens`` from the checkpoint's generation_config.json (token ids the
        model's author bans from the output, e.g. audio/image placeholder tokens): the default
        when a request does not set its own."""
        cached = getattr(self, "_suppress_ids_cache", None)
        if cached is not None:
            return cast(list[int], cached)
        # Shared with the text path: a hub id resolves to its cached snapshot directory.
        from .generation_suppress import default_suppress_ids

        ids: list[int] = []
        with contextlib.suppress(Exception):
            ids = default_suppress_ids(
                getattr(self, "_model_path", None), getattr(self, "_tokenizer", None)
            )
        self._suppress_ids_cache = ids
        return self._suppress_ids_cache

    # ── Stats ──

    def apc_snapshot(self) -> dict | None:
        """Prefix-cache (APC) occupancy and counters; None when the cache is off."""
        apc = self._apc_backend
        if apc is None:
            return None
        try:
            return cast(
                "dict | None",
                apc.snapshot() if hasattr(apc, "snapshot") else apc.stats_snapshot(),
            )
        except Exception:
            logger.debug("APC snapshot unavailable", exc_info=True)
            return None

    def apc_overview(self, max_entries: int = 200) -> dict | None:
        """Tiers, lookup counters and capped entry metadata (cache browser); None if APC is off."""
        apc = self._apc_backend
        fn = getattr(apc, "cache_overview", None)
        return fn(max_entries) if callable(fn) else None

    def apc_clear(self, tier: str) -> dict | None:
        """Drop one APC tier (``ram`` / ``warm`` / ``ssd``); None when the cache is off."""
        apc = self._apc_backend
        fn = getattr(apc, "clear_tier", None)
        if tier == "ram" and callable(fn):
            runner = self._batch_runner
            release = getattr(runner, "release_held_decode", None)
            if callable(release):
                release()  # a finished reply's cache still held for its follow-up would be stored after the clear
        return fn(tier) if callable(fn) else None

    def memory_admission_snapshot(self) -> dict | None:
        """Memory-admission counters and live headroom (None when the gate is off)."""
        runner = self._batch_runner
        gate = getattr(runner, "memory_gate", None)
        if runner is None or gate is None:
            return None
        snap: dict = gate.snapshot()
        snap["held_now"] = runner.memory_held()
        return snap

    def busy_snapshot(self) -> dict | None:
        """GPU-busy accounting of the batch runner (None before a model is loaded)."""
        runner = self._batch_runner
        return runner.busy_snapshot() if runner is not None else None

    def get_kv_cache_stats(self) -> dict:
        """Same shape as the text engine's, so /debug/kv-cache and /metrics cover both."""
        snap = self.apc_snapshot()
        if snap is None:
            return {"prefix_cache": {"enabled": False}}
        return {
            "apc": snap,
            "prefix_cache": {
                "enabled": True,
                "entries": snap.get("entries", 0),
                "hits": snap.get("lookups_hit", 0),
                "misses": snap.get("lookups_miss", 0),
            },
        }

    def get_stats(self) -> dict:
        uptime = time.monotonic() - self._start_time if self._start_time else 0.0
        stats = {
            "model": self._model_path,
            "loaded": self.is_loaded,
            "running": self._running,
            "has_vision": self._has_vision,
            "is_vlm": self._is_vlm,
            "num_requests_processed": self._num_requests_processed,
            "reasoning_tokens": self._total_reasoning_tokens,
            "uptime_seconds": uptime,
            "text_prompt_cache": self._text_prompt_cache.stats,
        }
        runner = self._batch_runner
        counts = getattr(runner, "phase_counts", None)
        if callable(counts):
            try:
                c = counts()
                # /debug/requests and the console's debug view read these two names.
                stats["active"] = c["prefill"] + c["decode"]
                stats["waiting"] = c["queued"]
                stats["phases"] = c
            except Exception:
                logger.debug("phase counts unavailable", exc_info=True)
        snap = self.apc_snapshot()
        if snap is not None:
            stats["apc"] = snap
        elif getattr(self, "_apc_refusal", None):
            stats["apc_refusal"] = self._apc_refusal
        arenas = getattr(self, "_estream_arenas", None)
        if arenas:
            from . import expert_stream

            stats["expert_streaming"] = expert_stream.stats(arenas)
        try:
            stats["pipeline"] = self._pipeline.get_stats()
        except Exception:
            logger.debug("operation failed", exc_info=True)
        return stats
