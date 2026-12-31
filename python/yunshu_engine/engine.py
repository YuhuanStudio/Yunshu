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

import asyncio
import collections
import contextlib
import gc
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from . import (
    fallbacks,
    gc_policy,
    media_keys,
    module_cache,
    next_turn,
    settings,
    stop_budget,
)
from .arch import registry
from .engine_generate import GenerateMixin, _RunnerCall
from .engine_load import LoadMixin
from .engine_media import MediaMixin
from .engine_prompt import PromptMixin, _VLMTextPromptCache
from .engine_stats import StatsMixin
from .exceptions import EngineStoppedError
from .memory_admission import (
    APC_FLUSH_KV_FACTOR,
    MemoryAdmissionError,
    MemoryBusyError,
)
from .reasoning_parser import get_reasoning_parser
from .request_tracker import keeping
from .types import EngineConfig
from .video_input import FrameGroup, LoadedVideo

logger = logging.getLogger(__name__)

PROBE_DEEP = 32768  # context tokens of the deep prefill probe (round_driver/probe.py)

# what a memory gate takes from the probe
_GATE_MEASURED = (
    "kv_per_token", "expand_per_token", "retained_per_token", "workspace", "workspace_bound", "cache_fixed",
    "flush_per_token", "ckpt_per_token", "ckpt_fixed", "ckpt_spans", "prefill_span",
)  # fmt: skip
_DISPOSALS: set[asyncio.Future] = (
    set()
)  # releases of cancelled starts still in flight (strong refs)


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


async def _end_on_stop(events):
    """``events``, ended with an error when a server stop is about to cut the reply."""
    async with contextlib.aclosing(events):
        async for event in events:
            if stop_budget.replies_must_end():
                raise EngineStoppedError("the server is shutting down")
            yield event


class _GaveWay(BaseException):
    """A probe stops between two spans for work that waits (no ``Exception``: the probe's own guards let it through)."""


class Engine(LoadMixin, MediaMixin, StatsMixin, PromptMixin, GenerateMixin):
    """Multimodal (mlx-vlm) model engine.

    Every request is served by ``BatchRunner``, which hosts the round driver
    (``round_driver/``): each request prefills on its own cache, then joins a
    shared decode batch with APC prefix reuse and — for Qwen3.5-family
    checkpoints — MTP/DFlash speculative decoding. Text-only mlx-lm
    models are served here too, loaded through mlx-vlm's text model classes like every other checkpoint
    (``_text_only``: model_manager's text classification, so no vision or audio part and a family both libraries know); a checkpoint mlx-vlm cannot load is refused at load.
    The pre-runner generation loops are recorded in
    docs/archive/legacy_vlm_loop/README.md.
    """

    needs_kv = (
        True  # decodes autoregressively: a KV cache beside the weights (ResidentModel)
    )
    _kv_format = "bf16"  # the resolved KV storage format (load sets it); the default for an engine built without load

    _media_refusal: str | None = None  # why this model takes no media (load)
    _text_only: bool = False  # set by load: model_manager classifies the checkpoint as a text model (ModelType.LLM)
    _split_prefill: bool  # set by runner_build: the load's split decision (the family install label)

    def __init__(
        self,
        model_path: str,
        config: EngineConfig | None = None,
    ) -> None:
        self._model_path = model_path
        self._kv_format = "bf16"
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

        from .kernels.scope import ModelScope, ScopedExecutor
        from .mlx_executor import get_mlx_executor

        self._kernel_scope = ModelScope(
            lambda: getattr(self.__dict__.get("_hooks"), "family", None)
        )
        self._executor = ScopedExecutor(get_mlx_executor(), self._kernel_scope)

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

    def has_active_requests(self) -> bool:
        return self._active_count > 0

    def interactive_work(self) -> bool:
        """An interactive request is queued or running on this model."""
        runner = self._batch_runner
        return runner is not None and runner.interactive_work()

    def end_background(self) -> None:
        """End this model's background requests with a retryable error (a request of the user needs its place)."""
        if self._batch_runner is not None:
            self._batch_runner.end_background()

    @property
    def has_vision(self) -> bool:
        return self._has_vision

    _estream_resident = 0.0  # resident share of routed experts for this load (0: all resident), set by load()

    async def start(self) -> None:
        if self._model is not None:
            self._running = True
            self._start_time = time.monotonic()
            return
        # Always load on the MLX executor thread — required for mlx-vlm models
        # whose weights must share the same GPU stream as compute
        from .memory_ledger import current_load, get_ledger, run_load, run_read

        self._load_beside_work = get_ledger().working(load=current_load.get())
        self._load_stage_seconds: dict[str, float] = {}
        self._reading_stop = threading.Event()
        try:
            await run_read(self._prefetch_load_files)
            lease = current_load.get()
            if self._reading_stop.is_set() or (
                lease is not None and lease.given_up.is_set()
            ):
                raise RuntimeError(
                    "Model load cancelled"
                )  # given up after the last file
            with self._load_stage("mlx_load"):
                await run_load(self._executor, self.load)
        except BaseException as exc:
            # load() failed or the start was cancelled: do NOT set _running=True, and release what the load built
            # (patches, tables, the model) so nothing outlives the engine nobody holds. A cancelled start leaves
            # the load thread running; it is released once that thread ends.
            self._running = False
            self._reading_stop.set()  # a cancelled start: the reading thread stops at its next file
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
        with self._load_stage("load_probe"):
            await self._load_probe()
        with self._load_stage("warm_prompts"):
            await self._warm_prompt_prefill()
        self._schedule_calibration()

    _calibration: asyncio.Task | None = None
    _spec_measured = False
    _serving_paths: dict | None = None  # B-362: status route's per-model fast paths
    _calibration_idle_s: float | None = None  # tests; else spec_calibrate.IDLE_S

    def _schedule_calibration(self) -> None:
        """After a load: measure head against plain later, when nothing runs (see ``spec_calibrate``). Only when
        the automatic choice loaded the head and this engine version has no verdict for this device + checkpoint."""
        choice = getattr(self, "_spec_choice", None)
        runner = getattr(self, "_batch_runner", None)
        pending = self._probe_pending is not None and runner is not None
        if choice is None:
            if pending:
                self._calibration = asyncio.ensure_future(self._measure_when_idle())
            return
        self._spec_measured = bool(choice.measured)
        if runner is None:
            return
        if choice.plain:
            runner.drafting_off = True
            # the engaged mode the verify tool reads is the last "Batch runner" line: the build line said mtp
            logger.info("Batch runner: draft=off (%s)", choice.reason)
        if (
            choice.automatic
            and choice.kind == "mtp"
            and not choice.measured
            and runner.drafter is not None
            and self._tokenizer is not None
            and settings.get_bool("YUNSHU_SPEC_CALIBRATE")
        ):
            self._calibration = asyncio.ensure_future(
                self._measure_when_idle(then_calibrate=True)
            )
        elif pending:
            self._calibration = asyncio.ensure_future(self._measure_when_idle())

    _probe_pending: tuple[bool, int | None] | None = None
    _load_beside_work = False

    # The put-off probe (a load beside running replies). Every state ends:
    #   state       gate.unmeasured  pending  asked   leaves it by
    #   unmeasured  yes              set      no      quiet for idle_s -> measuring; a request over the generous
    #                                                 bound is refused "retry" and sets asked
    #   asked       yes              set      yes     no file being read -> measuring at once (no idle wait)
    #   reading     yes              set      either  the pass does not start; next try a tick later
    #   measuring   yes              set      either  pass 1 measured (asked is cleared) -> pass 2; _GaveWay or a
    #                                                 read: gave way; an error or no figure: failed
    #   gave way    no if a pass     set      no      figures of the passes that measured are applied; next try a
    #               measured, else                    tick later, then when quiet (asked again while unmeasured)
    #               yes
    #   failed      no               none     -       (the generous bound stays: the formula reads ten times too little)
    #   settled     no               none     -       (both passes applied)
    # A first pass that measured and then an error or no figure: settled with the first figure (with its margin).
    # No room even for the short probe: it waits while other work runs; with nothing running the short one goes ahead.
    # Cancelled or unloaded: the task ends, nothing is waited for.
    # No "retry" for ever: asked only while unmeasured, and an asked pass cannot give way before it measured.
    async def _measure_when_idle(self, then_calibrate: bool = False) -> None:
        """The memory probe a load beside running replies put off, then the calibration. Never raises into anything
        that waits."""
        from . import spec_calibrate

        runner = self._batch_runner
        if self._probe_pending is not None and runner is not None:
            wanted = getattr(runner.memory_gate, "probe_wanted", None)
            asked = wanted.is_set if wanted is not None else lambda: False

            def busy() -> bool:
                return not asked() and self._other_work()  # "asked" holds for one pass

            idle_s = (
                spec_calibrate.IDLE_S
                if self._calibration_idle_s is None
                else self._calibration_idle_s
            )
            try:
                while self._probe_pending is not None:
                    await spec_calibrate.quiet_for(busy, idle_s, now=asked)
                    await asyncio.get_running_loop().run_in_executor(
                        self._executor,  # type: ignore[arg-type]  # ScopedExecutor
                        self._probe_and_apply,
                        runner,
                        busy,
                    )
                    if self._probe_pending is not None:
                        # "asked" skips the wait above: without this a file read makes it a spin on the MLX thread
                        await asyncio.sleep(spec_calibrate.TICK_S)
            except Exception:
                logger.warning("the idle memory probe failed", exc_info=True)
        if then_calibrate:
            await self._calibrate_spec()

    def _probe_and_apply(self, runner: Any, busy: Callable[[], bool]) -> None:
        """On the MLX thread: the put-off probe, twice, the larger figures kept. It looks before it starts and before
        every span, and gives way to work that waits; a figure measured while another model's files were read is
        not kept (both leave the probe pending)."""
        from . import probe_memo
        from .memory_ledger import Kind, get_ledger, reads

        def between() -> None:
            if busy():
                raise _GaveWay

        measure, packed_chunk = self._probe_pending  # type: ignore[misc]
        gate = runner.memory_gate
        wanted = getattr(gate, "probe_wanted", None)
        again = False  # it stays pending: gave way, or another model's files were read meanwhile
        booked = None
        measured = workspace = None
        try:
            between()
            started, running = reads()
            if running:
                again = True
                return
            deep, need = self._probe_room(gate)
            if need is None:
                again = True  # not even the short probe fits now: wait, requests hear "later"
                return
            booked = get_ledger().reserve("probe:memory", Kind.WORKSPACE, need)
            for _ in range(2):
                one, two = self._probe_memory(
                    measure, packed_chunk, between, **({} if deep else {"deep": False})
                )
                if one is None or two is None:
                    break  # it cannot be measured here; a pass that did measure is used
                if reads()[0] != started:
                    again = True
                    return
                measured, workspace = one, two
                probe_memo.store(self._probe_key(measure, packed_chunk), one, two)
                if wanted is not None:
                    wanted.clear()  # asked for one pass at once: the next gives way again
        except _GaveWay:
            again = True
        finally:
            if booked is not None:
                booked.release()
            try:
                if measured is not None and gate is not None:
                    self._apply_probe(gate, measure, packed_chunk, measured, workspace)
            finally:
                if not again:
                    self._probe_pending = None
                if gate is not None and (measured is not None or not again):
                    gate.unmeasured = False
                if gate is not None:
                    gate.second_due = again and getattr(gate, "one_pass", False)

    def _probe_room(self, gate: Any) -> tuple[bool, int | None]:
        """``(deep, bytes to book)`` for a put-off probe: the deep one, else the short one, else ``(False, None)`` while
        other work runs. Its need is taken from the generous bound of an unprobed model."""
        from .memory_admission import (
            PREFILL_STEP,
            kv_bytes_per_token,
            unmeasured_workspace,
        )

        fixed, per_token = unmeasured_workspace(self._config)
        kv = kv_bytes_per_token(self._config)
        deep = fixed + (per_token + kv) * PROBE_DEEP
        short = fixed + (per_token + kv) * 3 * PREFILL_STEP
        room = gate.available() if hasattr(gate, "available") else None
        if room is None or room >= deep:
            return True, deep
        if room >= short or not self._other_work():
            # nothing else runs: measure as a load does, or a Mac that never has this room refuses with "later" for ever
            return False, short
        return False, None

    def _apply_probe(
        self,
        gate: Any,
        measure: bool,
        packed_chunk: int | None,
        measured: Any,
        workspace: Any,
    ) -> None:
        from . import probe_memo

        found = probe_memo.recall(self._probe_key(measure, packed_chunk))
        if found is not None:
            measured, workspace = self._remembered(found)
        fresh = self._gate_from(measured, workspace, measure)
        if fresh is not None:
            for attr in _GATE_MEASURED:  # in place: others hold the gate itself
                setattr(gate, attr, getattr(fresh, attr))
            gate.one_pass = (
                found is None
            )  # one measurement only: a margin on the total until the second
            gate.rev = (
                getattr(gate, "rev", 0) + 1
            )  # waiting requests are estimated again

    @staticmethod
    def _remembered(found: tuple) -> tuple[Any, tuple[int, int]]:
        from .memory_admission import CacheCost

        cost, workspace, fixed = found
        measured = CacheCost(cost)
        measured.fixed = fixed
        return measured, workspace

    def _has_prefill_only(self, measure: bool) -> bool:
        """Prefill-only cache slots (GLM-5.x) count only when measured: such a model is probed at load."""
        if not measure:
            return False
        from .round_driver.layer import build_layer

        slots = build_layer(
            self._model, "generic", model_type=self._config.get("model_type")
        )
        return bool(slots.state.prefill_only and slots.state.prefill_only.slots)

    def _other_work(self) -> bool:
        """Whether anything but a calibration pass runs: a request of this engine, or work or a load elsewhere."""
        if self.has_active_requests():
            return True
        runner = self._batch_runner
        if runner is None:
            return False
        return bool(
            runner.ledger.working(exclude=getattr(runner, "_committed_owner", None))
        )

    async def _calibrate_spec(self) -> None:
        """Head vs plain, measured while idle; the faster mode applies to requests made after. A failed pass stores
        nothing and the per-shape table decides. Never raises into anything that waits."""
        from . import spec_calibrate, spec_select

        runner = self._batch_runner
        try:
            verdict = await self._measure_spec(runner, spec_calibrate)
        except Exception:
            logger.warning(
                "spec calibration failed; the static table decides", exc_info=True
            )
            verdict = None
        measured = verdict is not None
        if verdict is None and spec_select.table_loss(self._config):
            verdict = "none"
        if verdict is None or self._batch_runner is not runner:
            return
        self._spec_measured = measured
        runner.drafting_off = verdict == "none"
        logger.info(
            "Batch runner: draft=%s (spec calibration)",
            "off" if runner.drafting_off else "mtp",
        )

    async def _measure_spec(self, runner, spec_calibrate) -> str | None:
        import mlx.core as mx

        ids = [
            int(i)
            for i in self._tokenizer.encode(
                spec_calibrate.PROMPT, add_special_tokens=False
            )
        ]
        if not ids:
            return None
        active0 = mx.get_active_memory()
        from .batch_runner import TokenMaskProcessor

        def no_eos() -> list:
            # the end-of-turn ids are masked (a static mask, which keeps the row pipelinable): a short reply cannot void a pass
            return [
                TokenMaskProcessor(
                    eos_ids=list(self._get_eos_ids()),
                    suppress=None,
                    min_tokens=0,
                    ignore_eos=True,
                    top_n_sigma=0.0,
                )
            ]

        async def run_pass(draft: bool, cancel: threading.Event) -> float | None:
            runner.calibration_cancel = cancel
            try:
                stream = runner.aiter_tokens(
                    ids,
                    max_tokens=spec_calibrate.TOKENS,
                    temperature=0.0,
                    logits_processors=no_eos(),
                    cancel_event=cancel,
                    allow_draft=draft,
                )
                return cast("float | None", await spec_calibrate.stream_rate(stream))
            except Exception:
                if not cancel.is_set():
                    raise
                return None
            finally:
                runner.calibration_cancel = None

        passes = spec_calibrate.IdleCalibration(
            run_pass,
            self._other_work,
            idle_s=spec_calibrate.IDLE_S
            if self._calibration_idle_s is None
            else self._calibration_idle_s,
        )
        rates = await passes.rates()
        if rates is None:
            return None
        with_head, plain = rates
        choice = spec_calibrate.store_choice(self._model_path, with_head, plain)
        logger.info(
            "spec calibration: MTP head %.1f tok/s, plain %.1f tok/s -> %s (active memory %+.0f MiB, %d pass(es) given way)",
            with_head,
            plain,
            "MTP head" if choice == "mtp" else "plain decode",
            (mx.get_active_memory() - active0) / (1 << 20),
            passes.given_way,
        )
        return cast("str | None", choice)

    def spec_state(self) -> dict | None:
        """What a request made now drafts with, and whether this engine version measured that choice here."""
        choice = getattr(self, "_spec_choice", None)
        if choice is None:
            return None
        runner = getattr(self, "_batch_runner", None)
        off = (
            runner is None
            or getattr(runner, "drafter", None) is None
            or runner.drafting_off
        )
        return {
            "mode": "off" if off else choice.kind,
            "measured": self._spec_measured,
        }

    def path_state(self) -> dict | None:
        """The fast paths installed on this engine (B-362), for the status route: which serving
        kernels the model carries, each in words a user understands. ``None`` when the family
        installed nothing or the engine was not built through runner_build."""
        return getattr(self, "_serving_paths", None)

    def _probe_prompt_ids(self) -> list[int]:
        """The probe's prompt: what a chat request renders (the template's tokens for one short user turn), so the first step takes the
        shapes the serving kernels cover; a bare one-token prompt is a shape no request has (Flash-Next's GDN prework declines it)."""
        tok = self._tokenizer
        try:
            text = tok.apply_chat_template(
                [{"role": "user", "content": "Hello"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = [int(i) for i in tok.encode(text, add_special_tokens=False)]
            if len(ids) > 1:
                return ids[-64:]
        except Exception:  # noqa: BLE001 - a tokenizer with no chat template: the bare prompt
            pass
        return [int(i) for i in tok.encode("Hello", add_special_tokens=False)][:8] or [
            0
        ]

    async def _load_probe(self) -> None:
        """One real generation step through the serving path at load. A block or geometry assumption that does not hold for
        this family (a module spelled another way, a call convention, a cache shape) must fail here, loudly with the probe's own
        error text, not as a 500 on the first request of a model that reported itself loaded.

        It leaves no trace: no prefix-cache read or write (an empty write plan), no inter-token sample, the block-use counters put
        back. Its unused buffers are trimmed before ready when idle; beside another
        conversation the shared pool is left to the idle service."""
        if self._tokenizer is None or getattr(self, "_batch_runner", None) is None:
            return
        from . import batch_runner, engagement, fallbacks
        from .memory_ledger import current_load, get_ledger
        from .mlx_executor import sync_and_clear_cache

        t0 = time.monotonic()
        batch_runner.PROBING[0] = True
        try:
            with engagement.untraced(), fallbacks.untraced():
                ids = self._probe_prompt_ids()
                params = self._runner_kwargs(
                    max_tokens=2,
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
                    prompt_cache_plan={"writes": []},
                    **params,
                )
                while True:
                    try:
                        await call()
                        break
                    except MemoryAdmissionError:
                        load = current_load.get()
                        # refused for lack of room (a wait that ran out sets nothing): the weights stay, others go
                        if load is None or not load.short or load.more_room is None:
                            raise
                        short, load.short = load.short, 0
                        if not await load.more_room(short):
                            raise
        except Exception as exc:
            logger.error("load probe failed for %s", self._model_path, exc_info=True)
            with contextlib.suppress(Exception):
                await self.stop()
            if isinstance(exc, MemoryBusyError):
                # no fault of the model: the client is told why, and to try again
                raise MemoryBusyError(
                    f"Loading '{self.model_name}': its test request {exc}",
                    exc.retry_after_s,
                ) from exc
            if isinstance(exc, MemoryAdmissionError):
                raise MemoryAdmissionError(
                    f"'{self.model_name}' leaves no memory for a request: {exc}"
                ) from exc
            raise RuntimeError(
                f"{self.model_name}: load probe: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            batch_runner.PROBING[0] = False
        lease = current_load.get()

        def clear_when_idle():
            # The pool is shared by every model. The idle service trims it later; a
            # load must not synchronize and release another conversation's buffers.
            if not get_ledger().working(load=lease):
                sync_and_clear_cache()

        if not get_ledger().working(load=lease):
            with contextlib.suppress(Exception):
                await asyncio.get_running_loop().run_in_executor(
                    self._executor,  # type: ignore[arg-type]  # ScopedExecutor
                    clear_when_idle,
                )
        logger.info(
            "Load probe ok: one generation step through the serving path in %.0f ms",
            (time.monotonic() - t0) * 1000,
        )

    async def _dispose_failed_start(self, after_load: bool = False) -> None:
        """Stop the engine a failed or cancelled ``start`` left half built. ``after_load``: the load thread may
        still run (the start was cancelled); a no-op queued on the single MLX executor returns once it has ended."""
        if after_load:
            # A cancelled reader may still be inside a tokenizer/processor constructor. Let it
            # finish before clearing its assets, just as the MLX barrier waits for model setup.
            from .memory_ledger import run_read

            with contextlib.suppress(BaseException):
                await run_read(lambda handed: None)
            with contextlib.suppress(BaseException):
                await asyncio.get_running_loop().run_in_executor(
                    self._executor,  # type: ignore[arg-type]  # ScopedExecutor
                    lambda: None,
                )
        self._prefetched = None
        self._prefetched_assets = None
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
                await call()
                logger.info("Warm prompt prefilled: %d tokens", len(ids))
            except Exception:
                logger.warning("Warm prompt prefill failed", exc_info=True)

    def _forget_modules(self) -> None:
        """Drop what the family's kernels keep per module (plans holding weights) for the model and its drafters."""
        from .blocks import window_store
        from .round_driver import replay

        hooks = self._family_hooks()
        runner = self._batch_runner
        for module in (
            self._model,
            getattr(runner, "drafter", None),
            getattr(runner, "head_drafter", None),
        ):
            if module is None:
                continue
            try:
                hooks.forget(module)
            except Exception:  # noqa: BLE001 - the rest of the cleanup must still run
                logger.warning(
                    "forgetting a model's kernel tables failed", exc_info=True
                )
        lms = [
            getattr(getattr(runner, "driver", None), "lm", None),
            getattr(self._model, "language_model", None),
            self._model,
        ]
        # prompt-end blocks of this model (up to 768 MiB); other engines keep theirs
        replay.drop({module_cache.token(m) for m in lms if m is not None})
        targets = {
            target
            for m in lms
            if isinstance(target := getattr(m, "_yunshu_window_target", None), str)
        }
        window_store.drop(targets)
        self._release_scope()

    def _release_scope(self) -> None:
        """Forget this engine's kernel switches (on the MLX thread, between two jobs)."""
        from .kernels import scope

        if kernel_scope := getattr(self, "_kernel_scope", None):
            scope.release(kernel_scope)

    async def _stop_step(self, what: str, fn) -> None:
        """One of ``stop``'s jobs on the MLX thread. A failure is logged and never aborts the stop (the model
        would stay held); with no MLX thread left to take it, the job runs here. A slow one is logged."""
        began = time.monotonic()
        try:
            try:
                job = asyncio.get_running_loop().run_in_executor(
                    self._executor,  # type: ignore[arg-type]  # ScopedExecutor
                    fn,
                )
            except (
                RuntimeError
            ):  # shut down or broken: nothing else can be using the tables
                fn()
            else:
                await job
        except Exception:  # noqa: BLE001
            logger.warning("engine stop: %s failed", what, exc_info=True)
        took = time.monotonic() - began
        if took > stop_budget.ENGINE_WAIT_SECONDS or stop_budget.overdue():
            logger.warning("engine stop: %s took %.1fs", what, took)

    async def stop(self) -> None:
        """Stop and release resources.

        Idempotent: safe to call multiple times.
        """
        if not self._running and self._model is None:
            # a load that failed before it had a model has written its kernel switches already
            await self._stop_step("releasing kernel switches", self._release_scope)
            return
        if self._calibration is not None:
            self._calibration.cancel()
            await asyncio.gather(self._calibration, return_exceptions=True)
            self._calibration = None
        # Wait for active requests to complete before releasing model
        # to prevent use-after-free on _model during in-flight inference.
        import time as _time_mod

        deadline = _time_mod.monotonic() + stop_budget.limit(
            stop_budget.ENGINE_WAIT_SECONDS
        )
        while self.has_active_requests() and _time_mod.monotonic() < deadline:
            await asyncio.sleep(0.1)
        if self.has_active_requests():
            logger.warning("VLM stop(): active requests still pending after 10s wait")
            runner = self._batch_runner
            if runner is not None:
                # end them with an error before anything is torn down (on the MLX thread, between two steps)
                await self._stop_step("ending active requests", runner.fail_active)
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
            await self._stop_step("saving the prefix cache", apc.close)
        # on the MLX thread: these tables are shared with engines that are serving
        await self._stop_step("forgetting kernel tables", self._forget_modules)
        lm = getattr(self._model, "language_model", None)
        if lm is not None:
            from . import ane_ffn_runtime

            ane_ffn_runtime.close(lm)
        arenas = getattr(self, "_estream_arenas", None)
        if arenas:  # streamed experts: close the files, drop the arenas (their device memory) with this model
            from . import expert_stream

            expert_stream.release(arenas)
        self._estream_arenas = None
        runner = self._batch_runner
        if runner is not None:
            await self._stop_step("closing the batch runner", runner.close)
        self._hooks = None
        self._model = None
        self._tokenizer = None
        self._apc_backend = None
        self._apc_plan_manager = None
        self._apc_semantic_hash = None
        self._batch_runner = None
        self._processor = None
        self._processor_prepared = False
        self._prefetched_assets = None
        self._running = False
        if getattr(self, "_gc_policy", "default") != "default":
            gc_policy.unfreeze()
            self._gc_policy = "default"

        self._text_prompt_cache.clear()
        guard_counts = getattr(self, "_guard_token_counts", None)
        if guard_counts is not None:
            guard_counts.clear()
        self._backend_caps = None

        # the embedder's method keeps the object that holds the model
        self.__dict__.pop("embed", None)

        gc.collect()
        from .kernels.buffer_cache import release_pool
        from .mlx_executor import sync_and_clear_cache

        # the pooled K/V buffers of a finished reply have nothing left to serve (tens of MiB to GiB, held until the
        # next idle trim); this model's standing reply was released at close
        await self._stop_step("dropping the restore buffers", release_pool)
        await self._stop_step("clearing the cache", sync_and_clear_cache)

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

    def _derived_apc_capacity(self):
        """The APC resident size of a family that declares no ``APC_CAPACITY``: the cache cost the admission probe measured on the
        layer's own caches (bytes per token, and the fixed recurrent / conv state), which is what a stored checkpoint holds. None when
        no probe ran (admission off) or it measured nothing."""
        gate = getattr(getattr(self, "_batch_runner", None), "memory_gate", None)
        per_token = int(getattr(gate, "kv_per_token", 0) or 0)
        if per_token <= 0:
            return None
        from .arch.manifest import ApcCapacity

        return ApcCapacity(
            match=(),
            fixed_bytes=int(getattr(gate, "cache_fixed", 0) or 0),
            per_token_bytes=per_token,
            margin=1.2,  # the family tables' margin: short history growth and the chunk overhead of a nominal fit
            calibrated_from="the layer's measured cache cost (memory admission probe)",
        )

    def _apc_capacity_fits(self, input_ids) -> bool:
        """Avoid costly chunked prefill when this Qwen cache cannot be retained.

        Calibrated from 8K/32K/64K checkpoint resident-byte probes. Keep a
        matching existing checkpoint eligible even when the full new prompt
        exceeds budget: partial prefix reuse can still save prefill time.
        """
        manager = self._apc_backend
        if input_ids is None or manager is None:
            return True
        calibration = (
            registry.apc_capacity(self._config) or self._derived_apc_capacity()
        )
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
            # tokens only: the driver stores under its row salt (round_driver ``apc_salt``), which never equals the
            # semantic hash, and admission does not know the row's salt yet. The lookup stays salted.
            with manager.lock:
                return any(
                    len(entry.token_ids) >= 512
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

    async def run_on_mlx(self, fn, *args, workspace: int = 0):
        """Run ``fn(*args)`` on the MLX thread as this engine's request: admitted through the memory ledger
        (``workspace`` bytes beyond the weights, 0 = counted GPU-busy only) and holding the idle gate until the
        closure finishes (see ``run_leased``), so a router's pooling / cache work cannot race an unload."""
        from .active_tracking import _ADMITTED, _admitted
        from .mlx_executor import run_leased

        async with (
            contextlib.nullcontext()
            if id(self) in _ADMITTED.get()
            else _admitted(self, max(0, workspace))
        ):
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
            # to_thread carries the request's context: the peek keeps a token prefix only if the request may be kept
            ids = await asyncio.to_thread(
                self._peek_prompt_ids, messages, enable_thinking, tpl_extra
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
                # the rehearsal stores the conversation: under the request's own salt and adapter
                {k: kwargs[k] for k in ("cache_salt", "lora_adapter") if kwargs.get(k)},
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
        request_kwargs: dict | None = None,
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
            elif mode == "exact" and not getattr(manager, "prefill_grid", None):
                # end exactly at the next turn's header: the manager's turn boundary is
                # the checkpoint, the guard token is the header itself (an atom-grid layer
                # declines a store off its grid, so it takes the stride rule below)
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
                kwargs=request_kwargs or {},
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
            outcome = await call()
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
        from .memory_admission import kv_bytes_per_token, plan_for_config

        config = getattr(self, "_config", {}) or {}
        if kv_bytes_per_token(config) == 0:
            fallbacks.record(
                "memory_plan_kv_unknown",
                f"{config.get('model_type') or 'unknown'}: load plan with no readable KV geometry",
            )
        return plan_for_config(
            config,
            weights,
            apc_gb,
            total_bytes=self._memory_total_bytes(),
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
        from . import probe_memo
        from .memory_admission import kv_bytes_per_token, unmeasured_workspace

        probed = measure or packed_chunk is not None
        key = self._probe_key(measure, packed_chunk) if probed else None
        found = probe_memo.recall(key) if key else None
        self._probe_pending = None
        if found is not None:
            measured, workspace = self._remembered(found)
            logger.info("Memory admission: the probe's remembered result is used")
        elif (
            key
            and getattr(self, "_load_beside_work", False)
            and kv_bytes_per_token(self._config) > 0
            and not self._has_prefill_only(measure)
        ):
            # other replies are running: serve on a generous bound and measure when idle
            self._probe_pending = (measure, packed_chunk)
            measured, workspace = None, unmeasured_workspace(self._config)
            logger.info(
                "Memory admission: other work runs, probing when idle; until then a prefill chunk is taken to need %.1f GiB",
                workspace[0] / (1 << 30),
            )
        else:
            from .memory_ledger import reads

            started, running = reads()
            measured, workspace = self._probe_memory(measure, packed_chunk)
            clean = not running and reads()[0] == started
            if key and measured is not None and workspace is not None and clean:
                probe_memo.store(key, measured, workspace)
        gate = self._gate_from(measured, workspace, measure)
        if gate is not None and self._probe_pending is not None:
            gate.unmeasured = True
            gate.probe_wanted = threading.Event()
        return gate

    def _probe_key(self, measure: bool, packed_chunk: int | None) -> str:
        from . import probe_memo
        from .memory_admission import PREFILL_STEP

        return probe_memo.name(
            self._model_path,
            kind="generic" if measure else "packed",
            chunk=packed_chunk,
            step=PREFILL_STEP,
            split=None if measure else self._key_plan().split_invariant,
            memory=self._memory_total_bytes(),
            kv=self._kv_format,
            resident=self._estream_resident,
        )

    def _probe_memory(
        self,
        measure: bool,
        packed_chunk: int | None,
        between: Callable[[], None] = lambda: None,
        deep: bool = True,
    ):
        """``(cache cost, prefill workspace)`` measured on the model's own forward; None where a probe failed."""
        measured = None
        workspace = None
        from . import expert_stream
        from .memory_admission import PREFILL_STEP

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
                    measured = generic.measure_cache_cost(lm, only, between=between)
                except Exception:
                    logger.warning("cache cost probe failed", exc_info=True)
                try:
                    workspace = generic.measure_prefill_workspace(
                        lm, step=PREFILL_STEP, between=between
                    )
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
                        between=between,
                    )
                except Exception:
                    logger.warning("cache cost probe failed", exc_info=True)
                try:
                    workspace = probe.measure_prefill_workspace(
                        layer,
                        chunk,
                        long_from,
                        LONG_CHUNK,
                        step=PREFILL_STEP,
                        split=self._key_plan().split_invariant,
                        between=between,
                        **({} if deep else {"deep": 0}),
                    )
                except Exception:
                    logger.warning("prefill workspace probe failed", exc_info=True)
                logger.info(
                    "Memory admission probe (%s layer): cache %s B/token, prefill workspace %s",
                    layer.name,
                    measured,
                    workspace,
                )
        return measured, workspace

    def _gate_from(self, measured, workspace, measure: bool):
        from . import expert_stream
        from .memory_admission import build_gate

        gate = build_gate(
            self._config,
            measured=measured,
            workspace=workspace,
            total_bytes=self._memory_total_bytes(),
            ceiling_gb=settings.get("YUNSHU_MAX_MEMORY_GB"),
            reserve_gb=settings.get("YUNSHU_MEMORY_RESERVE_GB"),
        )
        bound = self._family_hooks().workspace_per_context_cap()
        if (
            gate is not None
            and bound is not None
            and workspace is not None
            and workspace[1] > bound[0]
        ):
            gate.workspace_bound = bound
            logger.info(
                "Memory admission: prefill workspace per context token %d B (probe fit) bounded at %d B from %d context tokens by the family's long-context bound",
                workspace[1],
                bound[0],
                bound[1],
            )
        arenas = getattr(self, "_estream_arenas", None)
        if gate is not None and arenas and measure:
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
        self._apc_weights_bytes = weights
        if budget is not None:
            gb = float(budget)
        else:
            ssd = self._apc_ssd_room_ok()
            self._apc_ssd_at_load = ssd
            gb = auto_memory_gb(self._memory_total_bytes(), weights, ssd_tier=ssd)
            logger.info(
                "APC RAM budget: %.0f GiB (auto%s)",
                gb,
                ""
                if ssd
                else "; no usable SSD tier, so the RAM tier holds long checkpoints",
            )
        if gb > 0 and settings.get("YUNSHU_MEMORY_ADMISSION"):
            import mlx.core as mx

            plan = self._memory_plan(
                int(mx.get_active_memory()) or weights, gb, self._model_path
            )
            for note in plan.notes:
                logger.warning("Memory plan: %s", note)
            gb = plan.apc_gb
        return gb

    def _apc_ssd_room_ok(self) -> bool:
        """Whether the APC SSD tier can take a long-session checkpoint: it is switched on and its volume has at
        least ``_SSD_MIN_ROOM_GIB`` above the free-space reserve (a fuller disk skips every spill)."""
        from . import paths
        from .apc.disk_budget import _probe, disk_usage, reserve_bytes
        from .apc_manager import _SSD_MIN_ROOM_GIB

        path = paths.apc_dir()
        if path is None:
            return False
        try:
            probe = _probe(Path(path))
            room = int(disk_usage(probe).free) - reserve_bytes(
                probe,
                float(settings.get("YUNSHU_CACHE_RESERVE_PCT")),
                int(float(settings.get("YUNSHU_CACHE_RESERVE_GB")) * (1 << 30)),
            )
        except OSError:
            return False
        return room >= _SSD_MIN_ROOM_GIB * (1 << 30)

    def _recheck_apc_budget(self) -> int:
        """Re-derive the APC RAM budget from the CURRENT disk state and shed down to it.

        ``_apc_memory_gb`` sizes the tier once at load (``auto_memory_gb`` with the SSD-room
        probe). The APC volume can free after load -- production 12-10: the volume had <8 GiB
        above reserve at load, so the budget took the ``_MAX_GIB_NO_SSD`` = 32 GiB ceiling; the
        volume later freed to 36 GiB of room and stayed usable. The stale 32 GiB RAM tier and its
        eviction handoff bound (``tier // 2`` = 16 GiB) then held a 13-17 GiB writer backlog
        (peak 95.7 GiB, swap 11.7 GB). When the SSD tier is usable and the load-time decision was
        the no-SSD ceiling, this drops ``memory_max_bytes`` to the SSD-tier budget the load formula
        would have produced (``_MAX_GIB`` = 1 GiB here -- the normal memory-first tier, where deep
        checkpoints live on SSD and only the hot tier is RAM-resident), and sheds the excess:
        entries leave through the spilling dictionary (written to SSD, not lost). An explicit
        ``YUNSHU_APC_MEMORY_GB`` is the user's choice and is never overridden. Only the LOWER
        direction runs at runtime -- raising the tier mid-run would admit more RAM exactly when the
        disk (and often memory) is tight, so that direction stays a restart. Called from the decode
        step's pressure path at most once a second; best-effort, never fails a step. Returns bytes
        freed (0 when the budget is unchanged).
        """
        manager = getattr(self, "_apc_backend", None)
        if manager is None or getattr(self, "_apc_budget_lowered", False):
            return 0
        if settings.get("YUNSHU_APC_MEMORY_GB") is not None:
            return 0  # an explicit user budget is never overridden
        if getattr(self, "_apc_ssd_at_load", True) or not self._apc_ssd_room_ok():
            return 0  # SSD was usable at load, or the disk is still unavailable: budget is correct
        from .apc_manager import auto_memory_gb

        target_gb = auto_memory_gb(
            self._memory_total_bytes(),
            getattr(self, "_apc_weights_bytes", 0),
            ssd_tier=True,
        )
        current_bytes = int(getattr(manager, "memory_max_bytes", 0))
        target_bytes = int(target_gb * (1 << 30))
        if target_gb <= 0 or target_bytes >= current_bytes:
            return 0
        manager.memory_max_bytes = target_bytes
        self._apc_budget_lowered = True
        freed = int(manager.shed_ram(current_bytes - target_bytes))
        from . import engagement

        engagement.count("apc_budget_rechecked")
        logger.info(
            "APC RAM budget recheck: SSD tier usable, RAM tier %.0f -> %.0f GiB, "
            "shed %.2f GiB to disk",
            current_bytes / (1 << 30),
            target_gb,
            freed / (1 << 30),
        )
        return freed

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

        from yunshu_engine.apc.fingerprint import (
            arithmetic_extra,
            checkpoint_fingerprint,
        )
        from yunshu_engine.apc.key_settings import numeric_settings_key

        prune = float(settings.get("YUNSHU_ESTREAM_PRUNE_COVERAGE"))
        # lossy expert pruning changes every hidden state: its cached states are not the unpruned model's (only when on,
        # so the namespaces of unpruned sessions stay valid)
        pruned = (
            {
                "estream_prune": round(prune, 4),
                "estream_prune_mode": str(settings.get("YUNSHU_ESTREAM_PRUNE_MODE")),
                "estream_prune_criterion": str(
                    settings.get("YUNSHU_ESTREAM_PRUNE_CRITERION")
                ),
            }
            if prune > 0.0
            else {}
        )
        # states saved with the rounded YaRN frequencies are not this model's any more (only
        # where the correction applies, so every other namespace stays)
        yarn = (
            {"yarn": "untruncated"} if getattr(self, "_yarn_untruncated", False) else {}
        )
        return checkpoint_fingerprint(
            self._model_path,
            extra={
                **pruned,
                **arithmetic_extra(settings.get, os.environ),
                **yarn,
                **numeric_settings_key(),
                "kv_precision": self._kv_format,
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
        atoms = getattr(self, "_apc_atom_grid", None)
        if atoms is not None:
            grid = f"+apc-grid{stride}-{atoms.key}-v4"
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
            ane=ane_ffn_runtime.kernel_suffix(lm) if lm is not None else "",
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
        from .apc_cache_check import Validator
        from .mtp_checkpoint import mtp_head_layers

        try:
            from mlx_vlm.models.cache import make_prompt_cache

            template = make_prompt_cache(lm)
        except Exception:
            template = None
        # the round driver's MTP drafting checkpoints carry the head's KV after the target's
        # (mlx-vlm's text config drops mtp_num_hidden_layers: read the checkpoint's config); the geometry of every other layer
        # is learned from the live caches (no config field names: a family with a second attention geometry is not special)
        validator = Validator(template, mtp_head_layers(self._model_path))
        disk.validator = validator
        self._apc_validator = validator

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
            if not lower_specs and settings.get_bool("YUNSHU_APC_DISK_CHUNKS"):
                disk.enable_chunks()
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
        disk.warm_exact_meta()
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

            from .memory_admission import GIB, default_reserve_bytes, host_room

            total = self._memory_total_bytes()
            reserve = settings.get("YUNSHU_MEMORY_RESERVE_GB")
            keep = (
                int(float(reserve) * GIB)
                if reserve is not None
                else default_reserve_bytes(total)
            )
            room = total - keep - int(mx.get_active_memory())
            free = host_room(squeeze=True)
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
            # The checkpoint's declared pair wins even if its vocabulary also
            # contains another family's think tokens (shared tokenizers do).
            co, cc = getattr(self, "_reasoning_channel_ids", (None, None))
            if co is not None and cc is not None:
                names = getattr(
                    self,
                    "_reasoning_channel_names",
                    ("<|channel>", "<channel|>", True),
                )
                cached = (co, cc, names[0], names[1], names[2])
            else:
                try:
                    ts = self._tokenizer.encode("<think>", add_special_tokens=False)
                    te = self._tokenizer.encode("</think>", add_special_tokens=False)
                except Exception:
                    ts = te = []
                if len(ts) == 1 and len(te) == 1:
                    cached = (ts[0], te[0], "<think>", "</think>", False)
                else:
                    cached = (None, None, "<think>", "</think>", False)
            self._reasoning_markers_cache = cached
        return cached

    def _tool_call_marker_id(self) -> int | None:
        """The native call-start token, else the injected ``<tool_call>`` token.

        A Kimi tool section or Gemma call also ends unclosed reasoning. Looking
        only for Qwen's spelling silently delivered those calls as reasoning.
        """
        cached = self.__dict__.get("_tool_call_marker_cache", False)
        if cached is False:
            from .tool_format import tool_formats

            markers = [f.start for f in tool_formats(self) if f.start]
            cached = None
            for marker in dict.fromkeys([*markers, "<tool_call>"]):
                try:
                    ids = self._tokenizer.encode(marker, add_special_tokens=False)
                except Exception:
                    continue
                if len(ids) == 1:
                    cached = int(ids[0])
                    break
            self._tool_call_marker_cache = cached
        return None if cached is None else int(cached)

    async def _runner_events(self, input_ids, **kw):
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
        events = _end_on_stop(events)
        path = settings.get_str("YUNSHU_DEBUG_STREAM_CAPTURE")
        if not path:
            async with contextlib.aclosing(events):
                async for event in events:
                    yield event
            return
        ids: list[int] = []
        pieces: list[str] = []
        finish = None
        prompt_list: list[int] = []
        round_trip = None
        with contextlib.suppress(Exception):
            from .roundtrip_capture import (
                RoundTripTracker,
                append_capture,
                flatten_ids,
            )

            prompt_list = flatten_ids(input_ids)
            tracker = getattr(self, "_roundtrip_tracker", None)
            if tracker is None:
                tracker = self._roundtrip_tracker = RoundTripTracker()
            round_trip = tracker.observe_prompt(prompt_list)
        try:
            async with contextlib.aclosing(events):
                async for event in events:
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
                append_capture(path, row)
                self._roundtrip_tracker.add(prompt_list, ids)

    def _count_prefix_cache(self, cached_tokens: int) -> None:
        """Prefix-cache hit / miss counter for one request (counted once, at the request's first token).

        A probe of ours is not a request (B-137, ``request_tracker.is_probe``): its hit or miss is about our
        own warm-up, and a warm-up that always misses would drag the served hit rate down."""
        from .request_tracker import is_probe

        if is_probe():
            return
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

    async def _runner_events_impl(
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
        cache_salt: str | None = None,
        chinese_english_penalty: float | None = None,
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
        from .text_utils import StopHoldbackBuffer, detok_segment, final_segment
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
        # grammar compiles run off the event loop (a cached grammar returns at once)
        constraint = (
            await asyncio.to_thread(self._build_text_constraint, json_schema)
            if json_schema is not None
            else self._build_text_constraint(json_schema)
        )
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
            last = _clean_special_tokens(final_segment(detok))
            if fed:
                fed[-1] += len(last)  # the flushed bytes belong to the last token
            tail = last if reasoning else holdback.feed(last) + holdback.flush()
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
        # Named tag formats have one leading thought (vLLM; Qwen also follows
        # omlx 6e7b5854/70317133):
        # once the leading block closed or answer text began, a think tag is
        # text the model wrote (code quoting the tags), not a new reasoning
        # boundary — it stays in the answer verbatim. The getattr keeps a
        # weightless test harness (no _model_path) on the generic path.
        reasoning_format = get_reasoning_parser(
            str(getattr(self, "_model_path", "") or "")
        )
        leading_think_only = reasoning_format.LEADING_BLOCK_ONLY
        # Only the rendered prompt can preopen a thought. A family's name
        # cannot distinguish R1, V3 chat mode, or a continuation after a tool.
        # With neither a prompt nor a generated opening, text is an answer.
        in_think = False
        think_locked = False
        # Gemma channel reasoning begins with a "thought" label line.
        label_buf: str | None = None

        def strip_label(text: str, *, final: bool = False) -> str:
            """Strip only the exact optional channel label, across any tokenizer cuts.

            A divergent prefix is reasoning immediately; a terminal partial label
            is reasoning too. Holding arbitrary short lines until a newline lost
            reasoning when the model omitted the label or the token limit fired.
            """
            nonlocal label_buf
            if label_buf is None:
                return text
            label_buf += text
            prefix = "thought\n"
            if not final and prefix.startswith(label_buf) and label_buf != prefix:
                return ""
            text, label_buf = label_buf.removeprefix(prefix), None
            return text

        if think_start is not None:
            prompt_reasoning_ids = [int(t) for t in input_ids[-64:]]
            if think_start in prompt_reasoning_ids:
                last_open = (
                    len(prompt_reasoning_ids)
                    - 1
                    - prompt_reasoning_ids[::-1].index(think_start)
                )
                in_think = (
                    think_end is None
                    or think_end not in prompt_reasoning_ids[last_open + 1 :]
                )
        thinking_tokens = 0
        count = 0
        framing_ids = getattr(self, "_message_framing_ids", None)
        in_header = False
        # Harmony-style channel headers (the family's declared frame): the generation prompt may end inside a
        # ``<|channel|>analysis<|message|>`` header, and each message the model writes opens with its own.
        chan = getattr(self, "_channel_framing", None)
        ch_state: str | None = None
        ch_label = ""
        ch_buf: list[int] = []  # the header being read: kept when it names a tool call
        tail_ids = [int(t) for t in input_ids[-16:]] if chan is not None else []
        if chan is not None and tail_ids and tail_ids[-1] == chan[2]:
            if chan[1] in tail_ids:
                at = len(tail_ids) - 1 - tail_ids[::-1].index(chan[1])
                try:
                    label = self._tokenizer.decode(tail_ids[at + 1 : -1])
                except Exception:
                    label = ""
                in_think = chan[4].get(label.strip()) == "reasoning_content"
        tool_marker = (
            self._tool_call_marker_id() if (tool_spec or tools_declared) else None
        )
        guide = (
            await asyncio.to_thread(self._tool_guide, tool_spec, in_think)
            if tool_spec
            else None
        )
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
        guard = chinese_english_penalty
        if guard is None:
            guard = float(settings.get("YUNSHU_CHINESE_ENGLISH_PENALTY"))
        if (
            guard > 0 and constraint_guide is None
        ):  # a schema or grammar decides the text itself
            from .zh_guard import ChineseEnglishGuard

            # the first one reads the whole vocabulary (about 0.3 s): off the event loop
            processors.append(
                await asyncio.to_thread(
                    ChineseEnglishGuard, self._tokenizer, input_ids, guard
                )
            )
        if constraint_guide is not None:
            from .constrained_spec import CombinedGuide

            guide = (
                CombinedGuide(constraint_guide, guide) if guide else constraint_guide
            )
        if lora_adapter:
            await self._load_lora_adapter(lora_adapter)
        async with contextlib.aclosing(
            self._batch_runner.aiter_tokens(
                input_ids,
                adapter=lora_adapter,
                cache_salt=cache_salt,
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
            )
        ) as tokens:
            async for token in tokens:
                count += 1
                stats.consumed = count
                lp = stats.last_logprob if logprobs else None
                if token in stop_ids:
                    tail, _ = drain_tail(in_think)
                    if in_think:
                        tail = strip_label(tail, final=True)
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
                # A framed-message family (the checkpoint's response_template): the message token, a text kind marker and the
                # recipient between them only mark the frame; the tool kind marker stays in the text as the call's start.
                swallow = False
                forced_text: str | None = None
                if chan is not None:
                    # the prompt may end in ``<|start|>assistant``: a recipient written next is still the header's
                    if (
                        count == 1
                        and ch_state is None
                        and chan[0] in tail_ids[-2:]
                        and self._tokenizer.decode([token]).lstrip().startswith("to")
                    ):
                        ch_state = "role"
                    if token == chan[0]:
                        ch_state, ch_label, ch_buf, swallow = "role", "", [token], True
                    elif token == chan[1]:
                        ch_state, ch_label, swallow = "label", "", True
                        ch_buf.append(token)
                    elif token == chan[2]:
                        words = ch_label.split()
                        kind = chan[4].get(words[0]) if words else None
                        ch_buf.append(token)
                        if " to=" in (header := self._tokenizer.decode(ch_buf)) or (
                            header.startswith("to=")
                        ):
                            # a message to a tool: the header is the call's start, the tool parser reads it
                            in_think, forced_text = False, header
                        else:
                            if ch_state == "label" and kind is not None:
                                if not in_think and kind == "reasoning_content":
                                    # A partial stop belongs to the final body
                                    # before this analysis header, never to the
                                    # thought (nor may drain_tail discard it).
                                    pending_answer = holdback.flush()
                                    if pending_answer:
                                        yield (
                                            pending_answer,
                                            None,
                                            "normal",
                                            None,
                                            thinking_tokens,
                                            None,
                                        )
                                    fed.clear()
                                in_think = kind == "reasoning_content"
                            swallow = True
                        ch_state, ch_buf = None, []
                    elif chan[3] is not None and token == chan[3]:
                        ch_state, ch_buf, swallow = None, [], True
                    elif ch_state is not None:
                        swallow = True
                        ch_buf.append(token)
                        if ch_state == "label":
                            ch_label += self._tokenizer.decode([token])
                if framing_ids is not None:
                    if token == framing_ids[0]:
                        in_header = swallow = True
                    elif in_header:
                        if token in framing_ids[1]:
                            in_header, swallow = False, True
                        elif token in (framing_ids[2], think_start):
                            in_header = False
                        else:
                            swallow = True
                if swallow or (
                    think_start is not None and token in (think_start, think_end)
                ):
                    # The tags only switch state; they are never shown as text —
                    # except in a leading-block-only format, where a tag after
                    # the leading block is answer text (leading_think_only).
                    if not swallow:
                        if (
                            leading_think_only
                            and think_locked
                            and token in (think_start, think_end)
                        ):
                            forced_text = (
                                open_text if token == think_start else close_text
                            )
                        else:
                            if not in_think and token == think_start:
                                pending_answer = holdback.flush()
                                if pending_answer:
                                    yield (
                                        pending_answer,
                                        None,
                                        "normal",
                                        None,
                                        thinking_tokens,
                                        None,
                                    )
                                fed.clear()
                            if in_think and label_buf:
                                yield (
                                    strip_label("", final=True),
                                    None,
                                    "reasoning",
                                    None,
                                    thinking_tokens,
                                    None,
                                )
                            in_think = token == think_start
                            if token == think_end:
                                think_locked = True
                            label_buf = "" if (channel and in_think) else None
                            in_header = False
                    if forced_text is None:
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
                    # fall through: the tag is answer text; the normal content
                    # path below carries it (holdback, stop strings, fed).
                if in_think and tool_marker is not None and token == tool_marker:
                    # Qwen3.5-family models sometimes open a tool call inside the reasoning
                    # block without closing it. The call marker ends reasoning implicitly
                    # (vLLM Qwen3ReasoningParser, SGLang Qwen3 detector), else the call is
                    # delivered as reasoning text and the client never sees it.
                    if label_buf:
                        yield (
                            strip_label("", final=True),
                            None,
                            "reasoning",
                            None,
                            thinking_tokens,
                            None,
                        )
                    in_think = False
                if in_think:
                    thinking_tokens += 1
                state = "reasoning" if in_think else "normal"
                if forced_text is not None:
                    segment = forced_text
                else:
                    # the same marker strip every text path applies to output text (engine_text)
                    segment = _clean_special_tokens(detok_segment(detok, token))
                if (
                    leading_think_only
                    and not think_locked
                    and not in_think
                    and segment.strip()
                ):
                    # answer text began: no block can open any more (the
                    # _text_seen rule of omlx's ThinkingParser)
                    think_locked = True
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
                if count >= max_tokens:
                    tail, hit = drain_tail(in_think)
                    if label_buf is not None and in_think:
                        text, tail = strip_label(text + tail, final=True), ""
                    yield (
                        text + tail,
                        token,
                        state,
                        "stop" if hit else "length",
                        thinking_tokens,
                        lp,
                    )
                    return
                if label_buf is not None and in_think:
                    text = strip_label(text)
                yield text, token, state, None, thinking_tokens, lp
        if stats.finish_reason == "cancel":
            yield (
                strip_label("", final=True),
                None,
                "reasoning" if in_think else "normal",
                "cancel",
                thinking_tokens,
                None,
            )
            return
        tail, hit = drain_tail(in_think)
        if in_think:
            tail = strip_label(tail, final=True)
        yield (
            tail,
            None,
            "reasoning" if in_think else "normal",
            "stop" if hit or count < max_tokens else "length",
            thinking_tokens,
            None,
        )

    # the engine acquires adapters itself (gateway: validate the id, pass it through)
    _self_manages_lora = True

    def get_lora_manager(self):
        """The per-row adapter bank of a text model (None: this engine has no adapters)."""
        return getattr(self, "_lora_manager", None)

    async def _load_lora_adapter(self, adapter_id: str | None) -> None:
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
            await asyncio.get_running_loop().run_in_executor(
                self._executor,  # type: ignore[arg-type]  # ScopedExecutor
                bank.load_adapter,
                adapter_id,
            )

    def _check_request_supported(
        self, image_paths, audio_paths, kwargs, videos=None
    ) -> None:
        adapter = kwargs.get("lora_adapter")
        if adapter and self.get_lora_manager() is None:
            raise ValueError(
                f"lora_adapter is not supported for model {self.model_name!r} (no adapters registered)"
            )
        if self._batch_runner is None:
            raise RuntimeError("VLM engine has no batch runner (model not loaded)")
        if (image_paths or audio_paths or videos) and self._media_refusal:
            raise ValueError(self._media_refusal)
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

    async def _stage_vision(
        self,
        messages,
        image_paths,
        audio_paths,
        enable_thinking,
        template_extra,
        videos,
        cancel_event,
    ):
        """Run the vision tower of an image-only request as one engine task per slice (``vision_steps``), so the
        other engines' decode rounds run between them; None when the model's tower is not one the slicer
        reproduces, the call carries other media, or (without a feature store) ``YUNSHU_AUX_SLICE_MS`` is 0. With a
        feature store only the images it does not hold are encoded."""
        from . import settings, vision_steps
        from .engine_work import run_stepped

        slice_ms = float(settings.get("YUNSHU_AUX_SLICE_MS") or 0.0)
        runner = self._batch_runner
        if runner is None or not image_paths or audio_paths or videos:
            return None
        if getattr(runner, "feature_store", None) is None and (
            slice_ms <= 0 or not vision_steps.supported(self._model)
        ):
            return None
        loop = asyncio.get_running_loop()

        def render():
            with keeping(cancel_event):
                return self._apply_vlm_template_with_cache(
                    messages,
                    enable_thinking=enable_thinking,
                    num_audios=0,
                    max_images=len(image_paths),
                    template_extra=template_extra,
                    frame_groups=None,
                )

        prompt = await loop.run_in_executor(self._executor, render)
        keep = bool(getattr(cancel_event, "cache_store", True))
        return await run_stepped(
            self,
            lambda: runner.vision_feature_steps(
                prompt, image_paths, slice_ms / 1000.0, keep
            ),
            cancel_event=cancel_event,
        )

    def _runner_input(
        self,
        messages: list[dict],
        image_paths: list[str],
        audio_paths: list[str],
        enable_thinking: bool | None,
        template_extra: dict | None,
        raw_text: str | list[int] | None = None,
        videos: list | None = None,
        staged: tuple | None = None,
    ):
        """Template + tokenize (and encode media) for one request on the MLX
        thread. Returns ``(token_ids, prompt_kwargs, apc_semantic_hash)``. ``staged``: the vision tower's result
        from ``_stage_vision`` (already run as several tasks)."""
        if isinstance(raw_text, list):
            return self._non_empty_ids(list(raw_text)), None, None
        if raw_text is not None:
            # Raw completion: tokenize the string exactly as the text engines do.
            from .text_utils import encode_raw_prompt

            raw_ids = encode_raw_prompt(self._tokenizer, raw_text)
            return self._non_empty_ids(list(raw_ids)), None, None
        if image_paths or audio_paths or videos:
            whole = [v for v in videos or () if isinstance(v, LoadedVideo)]
            groups = [v for v in videos or () if isinstance(v, FrameGroup)]
            prompt = self._apply_vlm_template_with_cache(
                messages,
                enable_thinking=enable_thinking,
                num_audios=len(audio_paths),
                max_images=len(image_paths) if image_paths else None,
                template_extra=template_extra,
                frame_groups=groups or None,
            )
            ids, pkw, salt = self._batch_runner.prepare_media(
                prompt,
                image_paths=image_paths,
                audio=self._audio_arg(audio_paths) if audio_paths else None,
                videos=[v.frames for v in whole] if whole else None,
                video_metadata=[v.processor_metadata for v in whole] if whole else None,
                staged=staged,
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
                reach_of=lambda text, token_ids: (
                    self._text_prompt_cache.prefix_tokens.reach(
                        self._tokenizer, text, token_ids
                    )
                ),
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
        # a content-keyed media prompt (media_keys): the row brings its whole prompt's embeddings, so an endpoint in
        # front of an image is as good as any; it only may not end inside one (below)
        keys = media_keys.prompt_keys(prompt_kwargs)
        keyed = keys is not None and media_keys.span_scope(prompt_kwargs)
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

                minimum = 0 if keyed else media_safe_prefix_min(ids, media)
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
        aligned = bool(getattr(manager, "aligned_points", False))
        if (prompt_kwargs is None or keyed) and plan.get("protocol") != "openai":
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
        if aligned:
            from .prompt_caching import align_prefill_plan

            points = align_prefill_plan(
                points,
                floor=manager.align_prefill_boundary,
                maximum=len(ids) - manager.exact_cache_guard_tokens,
                minimum=minimum,
            )
        if keyed:
            floor = manager.align_prefill_boundary if aligned else (lambda n: n)

            def cut(n: int) -> int:
                return media_keys.cut_outside_spans(keys, n, floor)

            for key in ("points", "writes"):
                merged: dict[int, int] = {}
                for n, ttl in points[key]:
                    if (m := cut(n)) > 0:
                        merged[m] = max(
                            ttl, merged.get(m, ttl)
                        )  # as align_prefill_plan
                points[key] = sorted(merged.items())
            points["lookup_points"] = sorted(
                {m for n in points["lookup_points"] if (m := cut(n)) > 0}
            )
        plan.update(points)
        if plan.get("tail"):
            plan["tail"] = (
                manager.align_prefill_boundary(plan["tail"])
                if aligned
                else plan["tail"]
            )
            if keyed:
                # it must name the checkpoint that is stored, or the next turn does not know it may restore it
                plan["tail"] = cut(plan["tail"])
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
            chinese_english_penalty=kwargs.get("chinese_english_penalty"),
            cache_salt=kwargs.get("cache_salt") or None,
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
            mirostat_tau=float(
                5.0 if kwargs.get("mirostat_tau") is None else kwargs["mirostat_tau"]
            ),
            mirostat_eta=float(
                0.1 if kwargs.get("mirostat_eta") is None else kwargs["mirostat_eta"]
            ),
            dry_multiplier=float(kwargs.get("dry_multiplier") or 0.0),
            dry_base=float(
                1.75 if kwargs.get("dry_base") is None else kwargs["dry_base"]
            ),
            dry_allowed_length=int(
                2
                if kwargs.get("dry_allowed_length") is None
                else kwargs["dry_allowed_length"]
            ),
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

    # ── Prompt Formatting ──

    @property
    def tokenizer(self) -> Any:
        """The loaded tokenizer (None before load)."""
        return getattr(self, "_tokenizer", None)

    @property
    def processor(self) -> Any:
        """The loaded multimodal processor (None before load, and for a text model)."""
        return getattr(self, "_processor", None)

    @property
    def hf_model(self) -> Any:
        """The loaded language-model object (None before load)."""
        return getattr(self, "_model", None)

    @property
    def is_running(self) -> bool:
        """Whether ``start`` ran and ``stop`` has not."""
        return bool(self._running)

    def can_duplex(self) -> bool:
        """The served gate, promoted by the lead after the live-model qualification."""
        from .arch.formats.senses import of

        return of(self._config).served_full_duplex

    def duplex_voices(self) -> list[str]:
        """Local reference voices; alloy selects the checkpoint's first voice."""
        voices = (self._config.get("yunshu_speech") or {}).get("voices") or {}
        return ["alloy", *sorted(name.lower() for name in voices)]

    async def open_duplex(
        self, *, voice="alloy", instructions="", tools=None, temperature=0.7
    ):
        """Internal qualification and Realtime entry: one persistent round-driver row."""
        from .duplex_session import open_session

        return await open_session(
            self,
            voice=voice,
            instructions=instructions,
            tools=tools or [],
            temperature=temperature,
        )

    @property
    def is_embedding_only(self) -> bool:
        """Whether this checkpoint only serves embeddings (read once from its files)."""
        cached = self.__dict__.get("_embedding_only")
        if not isinstance(cached, bool):
            from .checkpoint_kind import is_embedding_checkpoint

            cached = self._embedding_only = is_embedding_checkpoint(self._model_path)
        return cached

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
        """The model's context length (0 = unknown): ``context_limit.resolve`` over the live model and the checkpoint config."""
        from . import context_limit

        hit = context_limit.resolve(
            model=getattr(self, "_model", None), config=getattr(self, "_config", None)
        )
        return hit[0] if hit else 0

    # ── Helpers ──
