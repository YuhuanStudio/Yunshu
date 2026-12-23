"""Generate entry points of the Engine: generate / generate_stream, the collecting wrapper, the
streaming implementation and the VLM runner text helpers.

Moved verbatim from engine.py (ARCH s13, no behaviour change). Engine inherits GenerateMixin.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import functools
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any, cast

import mlx.core as mx

from . import (
    answer_now,
    engagement,
    next_turn,
)
from .engine_media import _request_temp_files
from .exceptions import EngineStoppedError
from .memory_admission import (
    BackgroundYieldedError,
    MemoryAdmissionError,
    memory_limit_error,
    metal_oom_refusal,
    refusal_text,
)
from .request import RequestOutput
from .request_tracker import current_actor
from .serving.work_scheduler import POLICY

logger = logging.getLogger("yunshu_engine.engine")


class _RunnerCall(functools.partial):
    """A runner request prepared on the MLX thread, to be awaited on the event loop.

    The batch runner's driver needs the (single) MLX executor, so the request is
    prepared there and its tokens are consumed by ``BatchRunner.aiter_tokens``
    (no thread waits for them); calling this returns the coroutine that does so.
    """


def _completion_count(stats) -> int:
    """Tokens the reply consumed: the consumer's count, else the runner's progress."""
    return max(
        0,
        int(getattr(stats, "consumed", 0) or stats.generated)
        - int(getattr(stats, "stop_dropped_tokens", 0) or 0),
    )


_UNSET: Any = object()  # "argument not given" (None is a real value for an orphan key)


class _ThreadSafeQueue:
    """Wraps asyncio.Queue for the MLX/consumer threads.

    ``put_bounded`` bounds data by the async consumer. ``put_nowait`` carries the terminal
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

    async def put_bounded(self, item, cancel) -> bool:
        """Bound the runner's producer by the async consumer, including slow clients (event-loop thread):
        False when ``cancel`` is set while the queue stays full."""
        # room: no Task / waiter / timer per token (single loop thread, order kept)
        if not self._q.full():
            self._q.put_nowait(item)
            return True
        put = asyncio.ensure_future(self._q.put(item))
        try:
            while True:
                done, _ = await asyncio.wait({put}, timeout=0.05)
                if done:
                    return put.exception() is None
                if cancel is not None and cancel.is_set():
                    return False
        finally:
            if not put.done():
                put.cancel()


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


def _record_completion(
    model_id: str, prompt: int, completion: int, cached: int, finish: str | None
) -> None:
    """One finished (``finish`` "error" for a failed one, None when abandoned) generation in the totals behind the console and ``/metrics``."""
    try:
        from .server_metrics import get_server_metrics

        get_server_metrics().record_request_complete(
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
            model_id=model_id,
        )
        from . import gateway_link

        sink = gateway_link.metrics()
        labels = {"model_id": model_id}
        if cached:
            sink.inc_counter("kv_cached_prompt_tokens", labels=labels, amount=cached)
        sink.inc_counter(
            "requests_finished", labels={**labels, "finish_reason": finish or "none"}
        )
    except Exception:  # noqa: BLE001 - accounting never fails a reply
        logger.debug("completion accounting failed", exc_info=True)


class GenerateMixin:
    # Provided by Engine and the other mixins (declared for the type checker only; no attribute is created here).
    _model: Any
    _batch_runner: Any
    _num_requests_processed: int
    _total_reasoning_tokens: int
    _temp_files: list[str] | None
    _temp_files_lock: threading.Lock
    if TYPE_CHECKING:

        @property
        def model_name(self) -> str: ...

    _cleanup_temp_files: Callable[..., None]
    _extract_images: Callable[..., Any]
    _extract_audio: Callable[..., Any]
    _resolve_videos: Callable[..., Any]
    _default_enable_thinking: Callable[..., Any]
    _raw_prompt_text: Callable[..., Any]
    _request_template_extra: Callable[..., Any]
    _track_pipeline: Callable[..., Any]
    _check_request_supported: Callable[..., Any]
    _settle_rehearsal_early: Callable[..., Any]
    _runner_kwargs: Callable[..., Any]
    _take_active_lease: Callable[..., Any]
    _count_prefix_cache: Callable[..., Any]
    _maybe_rehearse: Callable[..., Any]
    _runner_events: Callable[..., Any]
    _stage_vision: Callable[..., Any]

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
            messages,
            _params,
            self._orphan_key(messages, _params, _params.get("cancel_event")),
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

    def _orphan_key(self, messages, params: dict, cancel_event: Any) -> str | None:
        from . import orphan_adoption, settings

        if settings.get("YUNSHU_ORPHAN_GRACE_SECONDS") <= 0:
            return None
        if POLICY.is_background(getattr(cancel_event, "scheduling_priority", 0)):
            # an interactive retry must not wait for a row that pauses for it
            params = {**params, "class": "background"}
        return orphan_adoption.request_key(self.model_name, messages, params)

    def generate_stream(
        self, prompt=None, messages=None, cancel_event=None, orphan_key=_UNSET, **kwargs
    ) -> AsyncIterator[RequestOutput]:
        """Streaming generation. A client that vanishes mid-way parks the generation
        for ``YUNSHU_ORPHAN_GRACE_SECONDS``; an identical request adopts it (see
        ``orphan_adoption``)."""
        if isinstance(prompt, str):
            msgs = [{"role": "user", "content": prompt}]
        else:
            msgs = prompt if prompt is not None else (messages or [])
        if cancel_event is None:
            cancel_event = threading.Event()
        # ``generate`` already derived the key of the identical request: hash the
        # conversation once, not once per layer.
        key = (
            self._orphan_key(msgs, kwargs, cancel_event)
            if orphan_key is _UNSET
            else orphan_key
        )
        if getattr(cancel_event, "whole_reply", False) and POLICY.is_background(
            getattr(cancel_event, "scheduling_priority", 0)
        ):
            return self._whole_background_reply(msgs, cancel_event, key, kwargs)
        return self._adoptable_stream(msgs, cancel_event, key, kwargs)

    async def _whole_background_reply(
        self, msgs, cancel_event, key, kwargs: dict
    ) -> AsyncIterator[RequestOutput]:
        """A background reply its client gets in one piece: nothing leaves before it is complete, so a run that gave its
        memory to an interactive request starts again and the client (and its token account) sees one reply."""
        while True:
            outs: list[RequestOutput] = []
            async with contextlib.aclosing(  # type: ignore[type-var]  # an async generator at runtime
                self._adoptable_stream(msgs, cancel_event, key, kwargs)
            ) as stream:
                async for out in stream:
                    outs.append(out)
            failure = memory_limit_error(str(outs[-1].error or "")) if outs else None
            if not isinstance(failure, BackgroundYieldedError):
                break
            engagement.count("background_reply_restarted")
            self._num_requests_processed -= 1  # still the same request
        for out in outs:
            yield out

    async def _adoptable_stream(
        self, msgs, cancel_event, key, kwargs: dict
    ) -> AsyncIterator[RequestOutput]:
        from . import orphan_adoption, settings

        def start(real_cancel):
            return self._generate_stream_impl(
                messages=msgs, cancel_event=real_cancel, **kwargs
            )

        # a side call (title, suggestion: background, or kept out of the prefix cache) is not the conversation's
        # next turn: it ends nobody's parked reply
        side = POLICY.is_background(
            getattr(cancel_event, "scheduling_priority", 0)
        ) or not getattr(cancel_event, "cache_store", True)

        # whose conversation this is, read now: an orphan is detached after the request's context is gone
        owner = (
            current_actor.get(),
            kwargs.get("lora_adapter"),
            kwargs.get("cache_salt"),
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
                history=None
                if side
                else (
                    lambda: orphan_adoption.history_of(self.model_name, msgs, *owner)
                ),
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
        _staged = None
        if image_paths and _raw_text is None:
            try:
                _media_from = time.perf_counter()
                _staged = await self._stage_vision(
                    messages,
                    image_paths,
                    audio_paths,
                    enable_thinking,
                    tpl_extra,
                    videos,
                    cancel_event,
                )
                # the vision tower ran ahead of the template; a model it cannot run so is timed with the template
                _media_marks = getattr(_latency_info, "latency_marks", None)
                if _staged is not None and _media_marks is not None:
                    _media_marks["media_start"] = _media_from
                    _media_marks["media_end"] = time.perf_counter()
            except BaseException:
                self._release_request_temp_files(_req_temp_files, _temp_token)
                raise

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
                staged=_staged,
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

            try:
                await call()
            finally:
                with contextlib.suppress(Exception):
                    _safe_queue.put_nowait(None)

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
        _cached_tokens_count = 0
        _model_id = self.model_name

        _ended_normally = False
        _reply_parts: list[tuple[str, str]] = []
        _finish_seen: str | None = None
        _errored = False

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
                    _errored = True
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
                if output.finish_reason == "error":
                    _errored = True
                if output.finished and output.finish_reason != "error":
                    _ended_normally = True
                    _finish_seen = output.finish_reason
                if output.new_text:
                    _reply_parts.append((output.new_text, output.current_state))
                if output.prompt_tokens > 0:
                    _prompt_tokens_count = output.prompt_tokens
                if output.completion_tokens > 0:
                    _completion_tokens_count = output.completion_tokens
                if output.cached_tokens > 0:
                    _cached_tokens_count = output.cached_tokens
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
            _record_completion(
                _model_id,
                _prompt_tokens_count,
                _completion_tokens_count,
                _cached_tokens_count,
                "error" if _errored else _finish_seen,
            )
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

    async def _generate_vlm_runner_text(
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
        async with contextlib.aclosing(
            self._runner_events(input_ids, stats=stats, **params)
        ) as events:
            async for event in events:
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

    async def _stream_vlm_runner_text(
        self, input_ids: mx.array, req_id: str, queue: Any, **params
    ) -> None:
        """Streaming runner path with bounded delivery to the async consumer."""
        from .batch_runner import RunStats

        stats = RunStats()
        cancel_event = params.get("cancel_event")
        put = getattr(queue, "put_bounded", None)

        async def deliver(output: RequestOutput) -> bool:
            if put is not None:
                return cast(bool, await put(output, cancel_event))
            queue.put_nowait(output)
            return True

        prompt_tokens = len(input_ids)
        first_sent = False
        try:
            async with contextlib.aclosing(
                self._runner_events(input_ids, stats=stats, **params)
            ) as events:
                async for text, token, state, finish, thinking, lp in events:
                    reason = {"budget": "stop"}.get(finish, finish)
                    if not (text or reason or lp is not None):
                        continue
                    # the first token's own event can carry no text (a think tag, a partial
                    # character) and the runner can already be past token 1: flag the first
                    # event that has a token, once
                    first = token is not None and not first_sent
                    first_sent = first_sent or token is not None
                    ok = await deliver(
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
                            ttft_ms=round(stats.first_token_s * 1000, 1)
                            if first
                            else 0.0,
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
                        if isinstance(exc, (MemoryAdmissionError, EngineStoppedError))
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
