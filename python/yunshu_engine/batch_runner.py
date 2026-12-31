"""VLM text runner: admission, delivery and stats around the round driver.

Every request of a loaded VLM target is one row of the round driver (``round_driver/``), which
combines, per request:

- APC prefix reuse (exact + recurrent checkpoints for hybrid models),
- a speculative draft on the Qwen3.5 family and Flash-Next (the checkpoint's native MTP head or an
  external DFlash2 drafter; token-identical to plain decode),
- mlx-native sampling (temperature / top-p / top-k / min-p / seed),
- logits processors: repetition / presence / frequency penalties, logit bias and
  Yunshu's grammar / JSON-schema constraints.

The runner only yields token ids. Detokenizing, stop strings, thinking state and
queue delivery stay in ``Engine`` so every text path reports the same way.
GPU work runs on the serialized MLX executor thread; consumers read their
tokens from a queue on any other thread.
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import functools
import gc
import hashlib
import logging
import os
import queue
import threading
import time
import weakref
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import mlx.core as mx

from . import (
    audio_features,
    engagement,
    fallbacks,
    hit_stages,
    media_keys,
    media_probe,
    prompt_ids,
    settings,
    token_prefix,
)
from .apc_manager import (
    background_row,
    on_background_row,
    ram_only,
    recurrent_state_finite,
)
from .constraint_eos import GrammarDeadEndError
from .exceptions import EngineStoppedError
from .idle_memory import gpu_work
from .memory_admission import (
    ESTIMATE_MARGIN,
    HELD_MAX_S,
    LEVEL_CRITICAL,
    MemoryBusyError,
    device_failure,
)
from .memory_ledger import Asking, current_load
from .round_driver.contracts import CHUNK_WAIT
from .sampling_defaults import effective_temperature
from .sampling_processors import (  # noqa: F401
    ConstraintProcessor,
    CustomLogitsProcessor,
    Fp32LogitsProcessor,
    LogitBiasProcessor,
    TokenMaskProcessor,
)
from .serving.busy_time import BusyMeter
from .serving.lease_scope import lease_scope_now
from .serving.work_scheduler import POLICY, PRESENCE, event_priority
from .slice_host import SliceHost
from .text_logit_processors import GeneratedTokenPenalty

logger = logging.getLogger(__name__)


# Upper edges (seconds) of the per-request inter-token-gap histogram: 0.5 ms growing by 1.25x to ~20 s.
_itl_edges = tuple(0.0005 * 1.25**i for i in range(48))


PROBING = [
    False
]  # set by Engine._load_probe: the probe's tokens are not served traffic (no inter-token sample)


def _record_itl(gap: float) -> None:
    if PROBING[0]:
        return
    """One inter-token gap into ServerMetrics (the ITL percentiles the console and /metrics read)."""
    try:
        from .server_metrics import get_server_metrics

        get_server_metrics().record_itl(gap)
    except Exception:
        # harmless: a metrics sample is lost, no request is affected
        logger.debug("ITL recording failed", exc_info=True)


@dataclass
class RunStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    # Where the cached prefix came from ("ram", "ssd" or "none") and how long the lookup
    # (including an SSD reload) took; None until the request's cache lookup ran.
    cache_tier: str | None = None
    cache_reload_ms: float | None = None
    cache_device: str | None = (
        None  # the storage tier (volume) an SSD-tier hit came from
    )
    first_token_s: float = 0.0
    generated: int = 0
    # Tokens the engine's consumer has taken so far: what usage reports (``generated`` is the
    # runner's progress and can be ahead of it: a stop string ends the reply mid-round, the
    # consumer lags). 0 = not tracked.
    consumed: int = 0
    finish_reason: str | None = None
    stop_string_hit: bool = False  # a user stop string (not EOS) ended the request
    stop_string: str | None = None  # which one
    stopped_by: str | None = (
        None  # "repeat": the loop watch ended the reply (finish_reason "length")
    )
    stop_dropped_tokens: int = 0  # consumed tokens that lie wholly inside / after the matched stop (not in the reply)
    used_apc: bool = False
    used_draft: bool = False
    # Per-token {"token_id", "logprob", "top_logprobs": [...]} when requested.
    prompt_logprobs: list | None = None
    last_logprob: dict | None = None
    extra: dict = field(default_factory=dict)
    # Timing / progress (time.perf_counter() values; 0.0 = not reached yet). The
    # gateway reads them live for prefill-progress events and the per-response
    # ``x_yunshu`` stats.
    energy: dict | None = None  # populated off the MLX thread by gateway telemetry
    latency_marks: dict[str, float] = field(default_factory=dict)
    t_prefill_end: float = 0.0
    t_submit: float = 0.0  # handed to the runner
    t_admit: float = 0.0  # left the queue, handed to the generator
    # The first prefill atom of this request started running. Admission comes earlier: with several
    # requests the scheduler runs their atoms one at a time, so an admitted request waits for its turn.
    # ``tracks_prefill_start`` is set by the runner; a runner that does not track it counts admission as the start.
    t_prefill_start: float = 0.0
    tracks_prefill_start: bool = False
    t_first: float = 0.0  # first generated token
    t_last: float = 0.0  # latest generated token
    stood_s: float = 0.0  # between these two it stood still for other requests
    # turns of OTHER rows this request's own prefill atoms waited between (the round driver
    # interleaves rows on one Metal thread): ``x_yunshu.wait_ms``. Separate from ``stood_s``,
    # which is decode standing and comes off the decode speed.
    wait_s: float = 0.0
    prefill_done: int = 0  # prompt tokens computed so far (cache hits excluded)
    prefill_total: int = 0  # prompt tokens to compute (cache hits excluded)
    # False from admission until the cache hit is known: before that ``prefill_total`` is the whole
    # prompt, so a percentage computed from it would start wrong and then jump when the hit arrives.
    prefill_known: bool = True
    spec_mode: str | None = None  # "mtp" / "dflash" while a drafter is in use
    spec_drafted: int = 0
    spec_accepted: int = 0
    spec_rounds: int = 0  # verify rounds this request took part in
    spec_copy_rounds: int = 0  # of those, rounds that verified a copied run
    spec_copy_tokens: int = 0  # tokens those rounds committed
    request_id: str | None = None
    cache_reason: str | None = None
    spec_reason: str | None = None
    spec_details: list[str] = field(default_factory=list)
    spec_depth_drafted: list[int] = field(default_factory=list)
    spec_depth_accepted: list[int] = field(default_factory=list)
    structured_output: dict | None = None
    # Why the request still waits in the queue ("memory": the host has no headroom for it) and
    # the human-readable numbers; None once it is admitted or when it never waited.
    queue_reason: str | None = None
    queue_detail: str | None = None
    # Wall time of every stage between admission and the first token, in ms, keyed by stage name
    # (whatever ``hit_stages`` measured, plus wait_first / emit / other / total); None until the first token.
    turn_stages: dict[str, float] | None = None
    # Inter-token gaps of this request as the engine hands tokens out (tokens of one verify round arrive
    # together, so the gaps inside a round are ~0): the largest, and a fixed histogram for the p95.
    itl_max: float = 0.0
    itl_hist: list[int] = field(default_factory=lambda: [0] * (len(_itl_edges) + 1))
    itl_n: int = 0
    spec_block: int | None = None  # the drafter's block size (DFlash), when it has one

    @property
    def decode_s(self) -> float:
        """From the first token to the last, without the time it stood still for others."""
        return max(0.0, self.t_last - self.t_first - self.stood_s)

    def note_gap(self, gap: float) -> None:
        """One inter-token gap: O(1), no allocation."""
        if gap > self.itl_max:
            self.itl_max = gap
        self.itl_hist[bisect.bisect_left(_itl_edges, gap)] += 1
        self.itl_n += 1

    def itl_p95(self) -> float | None:
        """p95 of the gaps, as the upper edge of its histogram bucket (at most 25% high), never above the max."""
        if not self.itl_n:
            return None
        need = -(-self.itl_n * 95 // 100)
        seen = 0
        for i, count in enumerate(self.itl_hist):
            seen += count
            if seen >= need:
                return (
                    min(self.itl_max, _itl_edges[i])
                    if i < len(_itl_edges)
                    else self.itl_max
                )
        return self.itl_max

    @property
    def phase(self) -> str:
        if self.finish_reason is not None:
            return "done"
        if not self.t_admit:
            return "queued"
        if not self.t_first:
            if self.t_prefill_start or not self.tracks_prefill_start:
                return "prefill"
            return "queued"
        return "decode"


def _row_fault(job: Any) -> BaseException | None:
    """The grammar dead end an isolated processor recorded for this row, if any."""
    for proc in (
        *(getattr(job, "processors", None) or ()),
        getattr(job, "guide", None),
    ):
        fault = getattr(proc, "fault", None)
        if isinstance(fault, BaseException):
            return fault
    return None


def spec_safe_processors(processors) -> bool:
    """Every processor can be applied per row of a speculative window: mlx-lm's stateless
    repetition-penalty / logit-bias closures, the pure token mask and the generated-token
    penalty (``window_row``). Anything else keeps the request off the speculative lane."""
    for p in processors:
        if isinstance(
            p, (TokenMaskProcessor, LogitBiasProcessor, GeneratedTokenPenalty)
        ):
            continue
        if hasattr(p, "process_last_token"):
            return False
        if not getattr(p, "__module__", "").startswith("mlx_lm.sample_utils"):
            return False
    return True


def driver_allow_draft(
    allow_draft: bool,
    processors,
    logprobs: bool,
    guide,
    *,
    xtc: bool = False,
    sampled: bool = False,
) -> bool:
    """Whether a request's row may draft on the round driver (the driver's own ``add`` checks
    the rest: a sampled row needs the keyed sampler, ``xtc`` has none).

    Drafts: processors the driver applies one window row at a time (``driver.windowable``: token
    masks incl. min_tokens / top-n-sigma, logit bias, repetition penalty, one frequency /
    presence penalty), logprobs with or without them, and any invariant guide (tool-call or
    response-format, alone or combined) with either, on DFlash and on MTP head rows alike.
    Plain rows: XTC sampling (no keyed draw), a non-invariant guide, any other processor. A
    sampled row with logprobs drafts on MTP head rows too (``driver.row_logprobs`` reduces every
    window row on its own, so the report equals a plain step's). ``allow_draft`` False
    (the caller) always wins."""
    from .constrained_spec import driver_guide
    from .round_driver.driver import windowable

    # reporting adds an Fp32 processor; the driver does the fp32 readout itself
    rest = [p for p in (processors or []) if not isinstance(p, Fp32LogitsProcessor)]
    if not allow_draft or xtc:
        return False
    if guide is not None:
        return driver_guide(guide, logprobs, rest)
    return windowable(rest)


def driver_draft_refusals(
    allow_draft: bool, processors, logprobs: bool, guide, *, sampling=None
) -> list[str]:
    """Named versions of ``driver_allow_draft``'s restrictions, retained until admission."""
    from .constrained_spec import driver_guide
    from .round_driver.driver import windowable
    from .spec_eligibility import processor_refusal, sampler_refusals

    reasons = []
    if not allow_draft:
        reasons.append("draft: disabled for this request")
    reasons.extend(sampler_refusals(sampling))
    rest = [p for p in (processors or []) if not isinstance(p, Fp32LogitsProcessor)]
    if not windowable(rest):
        reasons.append(processor_refusal(rest))
    if guide is not None and not driver_guide(guide, logprobs, ()):
        reasons.append(
            f"guide: {type(guide).__name__} has no invariant speculative mask"
        )
    return reasons


def static_masks_only(processors) -> bool:
    """True when every processor is a static ban (a checkpoint ``suppress_tokens`` list or
    ``ignore_eos``) -- vacuously true for none. Such a mask never needs the token history, so
    a row that carries only it stays eligible for drafting and for lane promotion; the lane
    applies the same ban to its verify rows (``ProcessorWindow``) and to its copy drafts."""
    return all(
        isinstance(p, TokenMaskProcessor) and p.is_static for p in (processors or [])
    )


def build_penalty_processors(
    repetition_penalty: float,
    frequency_penalty: float,
    presence_penalty: float,
    logit_bias: dict[int, float] | None,
) -> list:
    """Logit bias, repetition penalty, then frequency / presence penalty.

    frequency / presence follow OpenAI (and the text path): every generated token counts
    (``GeneratedTokenPenalty``). ``repetition_penalty`` is not an OpenAI field; it stays
    mlx-lm's, over the last ``PENALTY_CONTEXT`` (20) prompt + generated tokens.
    """
    if (
        repetition_penalty in (None, 1.0)
        and not frequency_penalty
        and not presence_penalty
        and not logit_bias
    ):
        return []
    from mlx_lm.sample_utils import make_logits_processors

    from .constrained_spec import PENALTY_CONTEXT

    out: list = [LogitBiasProcessor(logit_bias)] if logit_bias else []
    if repetition_penalty not in (None, 1.0):
        out += make_logits_processors(
            repetition_context_size=PENALTY_CONTEXT,
            repetition_penalty=repetition_penalty,
        )
    if frequency_penalty or presence_penalty:
        out.append(GeneratedTokenPenalty(frequency_penalty, presence_penalty))
    return out


def _stamps(paths: list) -> list | None:
    """What changes when a file is rewritten or replaced; None when one cannot be examined."""
    try:
        return [
            (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for s in map(os.stat, paths)
        ]
    except OSError:
        return None


def _gib(n: int | None) -> str:
    return "n/a" if n is None else f"{n / (1 << 30):.2f} GiB"


def _weak_refs(objs) -> list:

    out = []
    for o in objs:
        with contextlib.suppress(TypeError):  # a slotted object takes no weak reference
            out.append(weakref.ref(o))
    return out


def _holders_of(refs: list) -> tuple[int, list[str]] | None:
    """(alive count, holder names) for the weak references that still resolve, None when all are gone."""
    alive = [o for r in refs if (o := r()) is not None]
    if not alive:
        return None
    try:
        return len(alive), _holders(alive)
    finally:
        del alive


def _holders(objs: list) -> list[str]:
    """Type names of what references ``objs``; plain containers (list, tuple, dict) are looked through, up to four levels."""
    import gc
    import types

    plain = (list, tuple, dict)
    skip = types.FrameType
    own = {"_holders", "up", "_holders_of", "release_held_decode"}
    names: set[str] = set()
    seen = {id(objs)}

    own_lists = {id(objs)}  # lists this diagnostic itself built or iterates

    def ours(h) -> bool:
        # an iterator over one of our own lists (the for-loops below) is not a holder of the caches
        return type(h).__name__.endswith("iterator") and any(
            id(r) in own_lists for r in gc.get_referents(h)
        )

    def up(o, depth: int, walk) -> None:
        refs = gc.get_referrers(o)
        own_lists.add(id(refs))
        for h in refs:
            if isinstance(h, skip) or id(h) in seen or ours(h):
                continue
            seen.add(id(h))
            if isinstance(h, types.CellType):
                # a closure variable: name the function that closes over it (a timer callback, a deferred job)
                for t in gc.get_referrers(h):
                    if isinstance(t, tuple):
                        for fn in gc.get_referrers(t):
                            if (
                                isinstance(fn, types.FunctionType)
                                and fn.__closure__ is t
                            ):
                                names.add(f"closure of {fn.__qualname__}()")
                continue
            if isinstance(h, plain):
                if depth < 4:
                    walk(
                        h, depth + 1, walk
                    )  # not by name: a self-calling closure is a cycle
            else:
                names.add(type(h).__qualname__)
                if (
                    depth > 0 and depth < 4
                ):  # an iterator or a bound object: what holds it (a suspended frame names its function)
                    grefs = gc.get_referrers(h)
                    own_lists.add(id(grefs))
                    for g in grefs:
                        if isinstance(g, types.FrameType):
                            if g.f_code.co_name not in own:
                                names.add(
                                    f"{type(h).__qualname__} in {g.f_code.co_name}()"
                                )
                        elif isinstance(g, types.GeneratorType):
                            names.add(
                                f"{type(h).__qualname__} in {g.gi_code.co_name}()"
                            )
                        elif id(g) not in seen and not isinstance(g, plain):
                            names.add(
                                f"{type(h).__qualname__} in {type(g).__qualname__}"
                            )

    for o in objs:
        up(o, 0, up)
    del (
        up
    )  # it calls itself: the closure is a cycle holding the caches it was asked about
    return sorted(names)


def _mem_state() -> str:
    """MLX active / cache and the process footprint, the three numbers the admission room is read from."""
    try:
        import mlx.core as mx

        from .footprint_sampler import self_footprint_bytes

        return (
            f"active {_gib(int(mx.get_active_memory()))} cache {_gib(int(mx.get_cache_memory()))} "
            f"footprint {_gib(self_footprint_bytes())}"
        )
    except Exception:
        return "memory state n/a"


def _special_tokens_for(model: Any, processor: Any) -> bool:
    """Special tokens are the template's (SPEC-177): a family whose chat template writes its own markers is
    tokenized without extras — the rendered prompt already carries them, and a second set corrupts the
    first-token distribution. The stock mlx-vlm ownership set decides which families those are; every other
    family keeps the stock ``True``. Measured on every family with a checkpoint on disk, ``add_special_tokens``
    True and False give the same ids (s177 order table), so this changes no family's prompt; it only drops a
    latent second BOS for the template-owning families whose tokenizer prepends one."""
    from mlx_vlm.utils import should_add_special_tokens

    return bool(
        should_add_special_tokens(
            str(getattr(getattr(model, "config", None), "model_type", "") or ""),
            processor,
        )
    )


def budget_tokenizer(processor: Any, tokenizer: Any) -> Any:
    """The tokenizer a thinking budget reads its template close from: the processor's own when there is one,
    the engine's otherwise. A text-only load has no processor ("text does not need the processor"), so without
    the fallback the budget reaches mlx-vlm with ``None`` and dies inside the generation step."""
    return getattr(processor, "tokenizer", None) or tokenizer


class BatchRunner(SliceHost):
    """The AR runner: owns the APC manager, the drafter and the admission of requests into the round driver. The slice
    loop it runs on is ``SliceHost``'s."""

    feature_store: Any = None
    audio_store: Any = None
    # renders the probe prompt of the images given (runner_build: the engine's media template)
    probe_render: Any = None
    probe_render_audio: Any = None

    singleflight = True
    PREFIX_WAIT_COST = 2

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        apc_manager: Any = None,
        apc_semantic_hash: int | None = None,
        drafter: Any = None,
        draft_block_size: int | None = None,
        apc_admit: Any = None,
        draft_kind: str = "mtp",
        executor: Any = None,
        head_drafter: Any = None,
        tokenizer: Any = None,
    ):
        super().__init__(executor, model=model)
        from .media_ids import media_token_ids

        self._media_token_ids = frozenset(media_token_ids(model))
        logger.info(
            "APC single-flight: enabled=%s source=%s",
            self.singleflight,
            __file__,
        )
        self.processor = processor
        # The engine's tokenizer: a text load has no processor, and a thinking budget reads the
        # template's close from a tokenizer either way.
        self.tokenizer = tokenizer
        # MemoryGate, set by the engine (None = no memory admission)
        self.memory_gate: Any = None
        # Engine-side APC RAM budget recheck, set by the engine (None = no recheck): the RAM
        # tier is sized once at load, so a disk that frees afterwards leaves a stale no-SSD tier.
        self._apc_budget_recheck: Any = None
        self._last_shed = 0.0
        # (bytes, active memory before, when) of a shed not yet judged; no shedding before this time
        self._shed_check: tuple[int, int, float] | None = None
        self._shed_stalled_until = 0.0
        self.apc_manager = apc_manager
        self.feature_store = (
            None  # encoded images by content (runner_build, feature_cache)
        )
        self.audio_store: Any = None  # the same store, for encoded audio clips
        self.apc_semantic_hash = apc_semantic_hash
        self.drafter = drafter
        self.head_drafter = (
            head_drafter  # dmtp: the MTP head that rides with a DFlash drafter
        )
        # the drafter actually attached: "none" without one (the constructor default "mtp" named a drafter that was not there)
        self.draft_kind = draft_kind if drafter is not None else "none"
        self.finish_cleanup_failures: dict[
            str, int
        ] = {}  # cleanup step -> raises (isolated)
        from . import penalty_context

        penalty_context.install()  # penalty context = the full prompt on an APC hit too
        self.draft_block_size = draft_block_size
        # Callable(input_ids) -> bool: skip APC when its checkpoints cannot fit,
        # so a cold request does not pay APC bookkeeping for nothing.
        self._apc_admit = apc_admit
        self._pending: list[_Job] = []
        self._prefix_producers: list[tuple[_Job, list[int]]] = []
        self._vocab_owner: Any = None
        self._ledger_owners: list[str] = []
        self._idle_owner = f"llm-runner:{id(self):x}"
        self.ledger.register_idle_releaser(self._idle_owner, release_idle_holders)
        # the slice loop sheds under memory pressure only while it runs; an idle runner needs its own look
        self._pressure_stop = threading.Event()
        threading.Thread(
            target=_watch_idle_pressure,
            args=(weakref.ref(self), self._pressure_stop),
            name="yunshu-apc-pressure",
            daemon=True,
        ).start()
        self.gc_guard: Any = None  # gc_policy.TtftGcGuard when YUNSHU_GC_POLICY=defer
        # Requests the engine has accepted, including ones still being
        # prepared (templating, image encoding) — the runner alone cannot see
        # those, and a request is only "alone" if the engine has no others.
        self.inflight = lambda: 0
        # All ids that end a turn (tokenizer + generation_config eos).
        self.stop_tokens: set[int] | None = None
        # KV precision of the Qwen3.5 layer's rows (YUNSHU_KV_PRECISION), None for other models.
        self.ragged_kv: str | None = None
        self.layer_blocks: dict = {}  # MODM P0: per plan kind block / served / native (reason), set by runner_build
        # Yunshu's round driver (round_driver/): every request of every model is a row in it
        # (packed Qwen3.5 / Flash-Next layer or the generic layer). Built by the engine.
        self.driver: Any = None
        self._background_driver: Any = None
        self._driver_jobs: dict[int, _Job] = {}
        PRESENCE.add_runner(self)
        # GPU-busy seconds: every executor slice, and the round driver's steps inside them
        # (``/v1/yunshu/status`` and ``/metrics`` report the cumulative counters).
        self.driver_busy_meter = BusyMeter()

    def _processor_fingerprint(self) -> str | None:
        """Everything that turns image bytes into pixel values, or None if unknown."""
        cached: str | None | int = getattr(self, "_proc_fp", 0)
        if cached != 0:
            return cached  # type: ignore[return-value]
        fp = None
        try:
            import json

            proc = self.processor
            parts = []
            front = getattr(proc, "feature_extractor", None)
            for obj in (getattr(proc, "image_processor", None) or proc, front):
                if obj is not None and hasattr(obj, "to_dict"):
                    parts.append(obj.to_dict())
            if parts:
                fp = type(proc).__name__ + json.dumps(
                    parts, sort_keys=True, default=str
                )
        except Exception as exc:
            logger.warning(
                "processor fingerprint failed (%s); image keys use pixel hashes",
                type(exc).__name__,
            )
            fallbacks.record("apc_proc_fingerprint_failed", repr(exc))
            fp = None
        self._proc_fp = fp
        return fp

    def _stored_feature_steps(
        self,
        vt,
        pixel_values,
        grid_thw,
        digests: list | None,
        slice_s: float,
        keep: bool = True,
    ):
        """The features of every image of the prompt, in order: stored ones as they are, the rest encoded one image
        at a time and stored. ``digests``: of the image files the pixels were read from; None (a file that cannot be
        read or changed while it was): encode every image, store none. ``keep`` false (a request that is not to be
        stored): the images already held are used, no new one is stored."""
        from .vision_steps import image_tower_steps

        store = self.feature_store
        assert store is not None
        grids = grid_thw.tolist()
        features: list = []
        start = 0
        for i, grid in enumerate(grids):
            end = start + grid[0] * grid[1] * grid[2]
            key = None if digests is None else (digests[i], tuple(grid))
            found = None if key is None else store.get(key)
            if found is None:
                found = yield from image_tower_steps(
                    vt,
                    pixel_values[start:end],
                    grid_thw[i : i + 1],
                    slice_s=slice_s,
                )
                if key is not None and keep:
                    store.put(key, found)
                yield  # a decode round between images, however small each is
            features.append(found)
            start = end
        out = mx.concatenate(features) if len(features) > 1 else features[0]
        mx.eval(out)
        return out

    def _start_digests(self, image_paths: list) -> tuple:
        """Hash the image files on a CPU thread while the MLX thread preprocesses them; ``_finish_digests`` takes the
        result and refuses it when a file changed meanwhile."""
        from concurrent.futures import ThreadPoolExecutor

        pool = self.__dict__.get("_key_pool")
        if pool is None:
            pool = self._key_pool = ThreadPoolExecutor(
                1, thread_name_prefix="media-key"
            )
        return (
            _stamps(image_paths),
            pool.submit(lambda: [media_keys.file_digest(p) for p in image_paths]),
        )

    def _finish_digests(self, image_paths: list, started: tuple) -> list | None:
        """The digests of ``_start_digests``, or None (a file that cannot be read, or changed while it was)."""
        stamps, future = started
        try:
            digests = future.result()
        except OSError:
            return None
        return (
            digests if stamps is not None and _stamps(image_paths) == stamps else None
        )

    def _media_scope(self) -> str:
        """``media_probe.passed`` when this model's images may be keyed at their own positions, else the property that
        fails; probed once, after the load (MLX thread)."""
        found = self.__dict__.get("_media_probe")
        if found is not None:
            return cast(str, found)
        failed, seconds = media_probe.probe(
            self._probe_run, media_probe.pictures, set(self._media_token_ids)
        )
        self._media_probe = failed
        engagement.count(
            "media_prefix_probe_pass"
            if failed == media_probe.passed
            else "media_prefix_probe_refused"
        )
        logger.info(
            "Media prefix probe: %s (%.0f ms, once per model)",
            "each image keyed at its own position"
            if failed == media_probe.passed
            else f"all media of a prompt key it together: {failed}",
            seconds * 1e3,
        )
        return failed

    def _audio_scope(self) -> str:
        """``_media_scope`` for audio clips: ``media_probe.passed`` when each may be keyed at its own position."""
        found: str | None = self.__dict__.get("_audio_probe")
        if found is not None:
            return found
        if getattr(self, "probe_render_audio", None) is None:
            return "no audio probe"
        failed, seconds = media_probe.probe(
            self._probe_run_audio, media_probe.sounds, set(self._media_token_ids)
        )
        self._audio_probe = failed
        engagement.count(
            "audio_prefix_probe_pass"
            if failed == media_probe.passed
            else "audio_prefix_probe_refused"
        )
        logger.info(
            "Audio prefix probe: %s (%.0f ms, once per model)",
            "each clip keyed at its own position"
            if failed == media_probe.passed
            else f"all media of a prompt key it together: {failed}",
            seconds * 1e3,
        )
        return failed

    def _probe_run_audio(self, clips: list) -> tuple[list[int], dict]:
        return self._probe_run(
            [], audio=clips, prompt=self.probe_render_audio(len(clips))
        )

    def _probe_run(
        self, image_paths: list, audio: list | None = None, prompt: str | None = None
    ) -> tuple[list[int], dict]:
        """One probe prompt through the processor and ``get_input_embeddings``, as ``prepare_media`` runs them."""
        from mlx_vlm.utils import prepare_inputs

        raw = prepare_inputs(
            self.processor,
            images=image_paths or None,
            prompts=prompt or self.probe_render(image_paths),
            **({"audio": audio} if audio else {}),
            image_token_index=getattr(self.model.config, "image_token_index", None),
            add_special_tokens=_special_tokens_for(self.model, self.processor),
        )
        data = {
            k: v
            for k, v in raw.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")
        }
        embed = self.model.get_input_embeddings(
            raw["input_ids"],
            raw.get("pixel_values"),
            mask=raw.get("attention_mask"),
            **data,
        )
        # what prepare_media hands the language model: the processor's other outputs beside the embeddings' own
        features = {
            **data,
            **{k: v for k, v in embed.to_dict().items() if v is not None},
        }
        features = {k: v for k, v in features.items() if v is not None}
        mx.eval([v for v in features.values() if isinstance(v, mx.array)])
        return raw["input_ids"][0].tolist(), features

    def _media_key_ids(
        self,
        input_ids,
        image_paths: list,
        raw: dict,
        digests: list | None,
        audio: list | None = None,
        videos: list | None = None,
    ) -> tuple[list, bool]:
        """``(key ids, span scope)`` of a media prompt. ``digests``: of the image files, None when they could not be
        read or changed while the processor read them.

        Images alone are keyed at their own positions on a model the probe passed; otherwise (audio or video, which
        the probe does not cover, a refused model, placeholders that do not line up) every medium counts at every
        position. Without a processor fingerprint or file digests the processed arrays name the content instead."""
        processor = self._processor_fingerprint()
        if processor is None or (image_paths and digests is None):
            fallbacks.record(
                "media_keys_from_arrays",
                "media content named by its processed arrays (processor settings unknown or a file changed)",
            )
            processor, digests = processor or "", [media_keys.processed_digest(raw)]
            span = False
        else:
            digests = list(digests or ())
            # one kind of medium per prompt can be keyed where it stands: its runs line up with its digests
            span = not videos and not (audio and image_paths)
        for item in (*(audio or ()), *(videos or ())):
            digests.append(hashlib.sha256(media_keys.describe(item)).digest())
        scope = None
        if span:
            scope = self._audio_scope() if audio else self._media_scope()
        # a refused audio (or video) prompt keeps the layout in its key, as before clips were keyed by place
        if not span or (audio and scope != media_probe.passed):
            digests.append(media_keys.layout_digest(raw))
        grid = raw.get("image_grid_thw")
        vision = getattr(getattr(self.model, "config", None), "vision_config", None)
        arguments = (
            input_ids[0].tolist(),
            set(self._media_token_ids),
            digests,
            None if grid is None or not span else grid.tolist(),
            getattr(vision, "spatial_merge_size", 1),
            processor.encode(),
        )
        if scope == media_probe.passed:
            keys = media_keys.image_key_ids(*arguments, by_span=True)
            if keys is not None:
                return keys, True
            fallbacks.record(
                "media_keys_unaligned",
                "image placeholders do not line up with the images: all media key the prompt together",
            )
        return cast(list, media_keys.image_key_ids(*arguments, by_span=False)), False

    def prepare_media(
        self,
        prompt: str,
        image_paths: list[str] | None = None,
        audio: list | None = None,
        videos: list | None = None,
        video_metadata: list | None = None,
        staged: tuple | None = None,
    ):
        """Preprocess + encode images / audio / videos for one prompt on the MLX thread.

        ``staged``: ``(raw, image_features, digests)`` from ``vision_feature_steps`` (the same preprocessing and vision tower,
        run as several engine tasks): the tower is not run again.

        ``audio`` is the preloaded waveform list from ``Engine._audio_arg``;
        the processor turns it into ``input_features`` (and masks), which ride
        in the prompt kwargs to the model's ``get_input_embeddings``. Returns
        ``(input_ids, prompt_kwargs, apc_semantic_hash)``. ``videos`` are decoded
        ``(T, C, H, W)`` frames (``video_metadata``: their source frame indices and fps; the
        processor expands the video placeholder and returns ``pixel_values_videos`` /
        ``video_grid_thw``). The APC salt hashes
        the processed pixel values, video patches and audio features, so a prefix is only
        reused for the same media content (never across media or with
        text-only prompts).
        """
        from mlx_vlm.utils import prepare_inputs

        from .mrope import clear_rope_state

        started = (
            self._start_digests(image_paths) if image_paths and staged is None else None
        )
        raw = (
            staged[0]
            if staged is not None
            else prepare_inputs(
                self.processor,
                images=image_paths or None,
                audio=audio or None,
                videos=videos or None,
                **(
                    {"video_metadata": video_metadata}
                    if videos and video_metadata
                    else {}
                ),
                prompts=prompt,
                image_token_index=getattr(self.model.config, "image_token_index", None),
                add_special_tokens=_special_tokens_for(self.model, self.processor),
            )
        )
        input_ids = raw["input_ids"]
        pixel_values = raw.get("pixel_values")
        if image_paths and pixel_values is None and staged is None:
            # fail closed: a processor without an image processor drops the images, and the model would answer
            # as if none were sent (12-16: GLM-OCR loaded with a tokenizer-only AutoProcessor backend)
            raise ValueError(
                "this model's processor produced no image inputs; the request's images cannot be read"
            )
        data = {
            k: v
            for k, v in raw.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")
        }
        if not self.busy():
            # Stale mRoPE state from an earlier request; while a batch runs,
            # its rows carry their own positions / deltas.
            clear_rope_state(self.model)
        embed = None
        if audio and not image_paths and not videos:
            embed = self._stored_audio_embed(input_ids, raw, data, audio)
        if embed is None:
            embed = self.model.get_input_embeddings(
                input_ids,
                pixel_values,
                mask=raw.get("attention_mask"),
                **data,
                **({"cached_image_features": staged[1]} if staged is not None else {}),
            )
        kwargs = {**data, **{k: v for k, v in embed.to_dict().items() if v is not None}}
        digests = staged[2] if staged is not None else None
        if started is not None:
            digests = self._finish_digests(image_paths or [], started)
        if self.apc_manager is not None:
            # the text namespace: the keys name the media
            kwargs["yunshu_key_ids"], kwargs["yunshu_span_keys"] = self._media_key_ids(
                input_ids, image_paths or [], raw, digests, audio, videos
            )
        return input_ids[0], kwargs, None

    def _stored_audio_embed(self, input_ids, raw: dict, data: dict, audio: list):
        """``audio_features.embed`` for this prompt, or None when the store, the model or the processor cannot."""
        store = getattr(self, "audio_store", None)
        processor = self._processor_fingerprint()
        if store is None or processor is None or self._audio_cache_scope() != "":
            return None
        keys = [
            ("audio", processor, hashlib.sha256(media_keys.describe(clip)).digest())
            for clip in audio
        ]
        return audio_features.embed(
            self.model,
            input_ids,
            raw.get("attention_mask"),
            data,
            set(self._media_token_ids),
            store,
            keys,
        )

    def _audio_cache_scope(self) -> str:
        """``""`` when a prompt put together from clips encoded one at a time gives the decoder what the whole
        prompt does, else why not; probed once, after the load (MLX thread)."""
        found: str | None = self.__dict__.get("_audio_cache_probe")
        if found is not None:
            return found
        if getattr(self, "probe_render_audio", None) is None:
            return "no audio probe"
        try:
            found = self._probe_audio_cache()
        except Exception as exc:  # noqa: BLE001 - fail closed: encode every clip, every turn
            logger.warning("audio feature probe failed", exc_info=True)
            fallbacks.record("audio_feature_probe_failed", repr(exc))
            found = f"probe error: {type(exc).__name__}"
        self._audio_cache_probe = found
        logger.info(
            "Audio feature store: %s",
            "clips are encoded once"
            if not found
            else f"off, every turn encodes its clips again: {found}",
        )
        return found

    def _probe_audio_cache(self) -> str:
        from mlx_vlm.utils import prepare_inputs

        from .feature_cache import FeatureStore

        clips = media_probe.sounds("")[:2]
        raw = prepare_inputs(
            self.processor,
            audio=clips,
            prompts=self.probe_render_audio(len(clips)),
            image_token_index=getattr(self.model.config, "image_token_index", None),
            add_special_tokens=_special_tokens_for(self.model, self.processor),
        )
        data = {
            k: v
            for k, v in raw.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")
        }
        ids, mask = raw["input_ids"], raw.get("attention_mask")
        whole = self.model.get_input_embeddings(ids, None, mask=mask, **data)
        parts = audio_features.embed(
            self.model,
            ids,
            mask,
            data,
            set(self._media_token_ids),
            FeatureStore(1 << 30),
            [("probe", i) for i in range(len(clips))],
        )
        if parts is None:
            return "placeholders do not line up with the clips"
        a, b = (
            {k: v for k, v in x.to_dict().items() if v is not None}
            for x in (whole, parts)
        )
        length = ids.shape[1]
        return media_probe.compare_head(a, b, length, length)

    def vision_feature_steps(
        self, prompt: str, image_paths: list[str], slice_s: float, keep: bool = True
    ):
        """Preprocess one image prompt and run the vision tower in slices (a generator for ``run_stepped``); returns
        ``(raw, image_features, digests)`` for ``prepare_media(staged=...)``. Only for a model ``vision_steps.supported``,
        or one with a feature store (then only the images not stored are encoded). ``digests``: of the image files,
        taken before the processor read them and only if they did not change while it did (else None)."""
        from mlx_vlm.utils import prepare_inputs

        from .vision_steps import glm_ocr_vision_steps

        started = self._start_digests(image_paths)
        raw = prepare_inputs(
            self.processor,
            images=image_paths,
            prompts=prompt,
            image_token_index=getattr(self.model.config, "image_token_index", None),
            add_special_tokens=_special_tokens_for(self.model, self.processor),
        )
        digests = self._finish_digests(image_paths, started)
        yield
        vt = self.model.vision_tower
        pixel_values = raw["pixel_values"].astype(vt.patch_embed.proj.weight.dtype)
        if self.feature_store is not None:
            features = yield from self._stored_feature_steps(
                vt, pixel_values, raw["image_grid_thw"], digests, slice_s, keep
            )
            return raw, features, digests
        features = yield from glm_ocr_vision_steps(
            vt, pixel_values, raw["image_grid_thw"], slice_s=slice_s
        )
        return raw, features, digests

    # ── Scheduling ──────────────────────────────────────────────────────
    #
    # Requests submit a job and read tokens from their own queue on any thread.
    # One driver owns the GPU: it runs on the serialized MLX executor in short
    # slices (admit, one driver step, dispatch) and resubmits itself while work
    # remains, so prep for new requests (templating, image encoding) interleaves.
    #
    # - Every request is a row of the one round driver (round_driver/): the packed Qwen3.5 /
    #   Flash-Next layer with speculation, or the generic layer on the model's own forward. The row
    #   carries its sampling params and seed, its logits processors and guide; prefill is one
    #   request at a time.
    # - The runner owns admission (memory gate, prefix single-flight, background rows waiting for
    #   interactive ones), the stats and the delivery queues; the driver owns the GPU work.

    #: requests do not draft (the measured or remembered verdict is plain decode); read when a job is made, so a
    #: change never touches a reply that is running
    drafting_off = False
    #: the cancel event of the head-against-plain pass in progress
    calibration_cancel: Any = None

    def _drafting(self, allow_draft: bool, cancel_event: Any) -> bool:
        """Whether the job being made drafts. A head-against-plain pass (spec_calibrate) gives way to any other
        job, and only it drafts while drafting is off."""
        measuring = self.calibration_cancel
        own = measuring is not None and cancel_event is measuring
        if measuring is not None and not own:
            measuring.set()
        return bool(
            allow_draft and self.drafter is not None and (own or not self.drafting_off)
        )

    def _new_job(
        self,
        input_ids,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        seed: int | None = None,
        logits_processors: list | None = None,
        allow_draft: bool = True,
        ngram: bool = False,
        prompt_kwargs: dict | None = None,
        apc_semantic_hash: int | None = None,
        cancel_event: Any = None,
        stats: RunStats | None = None,
        logprobs: bool = False,
        top_logprobs: int = 0,
        prompt_logprobs: int | None = None,
        thinking_budget: int | None = None,
        prompt_preopens_thinking: bool = False,
        thinking_start_token: str = "<think>",
        thinking_end_token: str = "</think>",
        xtc_probability: float = 0.0,
        xtc_threshold: float = 0.0,
        xtc_special_tokens: list | None = None,
        typical_p: float = 1.0,
        mirostat: int = 0,
        mirostat_tau: float = 5.0,
        mirostat_eta: float = 0.1,
        guide: Any = None,
        prompt_cache_plan: dict | None = None,
        first_delivery: threading.Event | None = None,
        adapter: str | None = None,
        cache_salt: str | None = None,
        speech_tap: Any = None,
    ) -> _Job:
        """A request's row job (sampling, processors, guide, thinking budget, cache seams) before it is queued; ``stats`` is filled in as generation runs."""
        stats = stats if stats is not None else RunStats()
        ids = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
        if not ids:
            # a zero-token prompt cannot be prefilled: refuse before anything is queued.
            from .context_budget import require_non_empty_prompt

            require_non_empty_prompt(ids)
        if (
            prompt_kwargs
            and apc_semantic_hash is None
            and media_keys.prompt_keys(prompt_kwargs) is None
            and self.apc_manager is not None
        ):
            # Prepared prompt inputs carry media that the token ids do not identify; without their own salt the
            # prefix cache would hand one clip's or image's checkpoint to another. Refuse, never serve it.
            raise ValueError(
                "a row with prompt inputs needs apc_semantic_hash (the media's prefix-cache salt)"
            )
        from .request_tracker import current_request_id

        stats.request_id = (
            getattr(cancel_event, "client_request_id", None) or current_request_id.get()
        )
        stats.prompt_tokens = len(ids)
        sampled = temperature is not None and temperature >= 1e-6
        temperature = effective_temperature(temperature, top_k, min_p, xtc_probability)
        greedy = temperature is None or temperature < 1e-6
        if sampled and greedy:
            engagement.count(
                "one_token_greedy"
            )  # the filters keep one token: decoded greedily (fused argmax, spec lane)
        processors = list(logits_processors or [])
        # A row may draft when the engine built a drafter; the driver decides per row (``driver_allow_draft``
        # below, then ``RoundDriver.add``) which request kinds draft: sampled rows draw from a position-keyed
        # sampler, so accepting a draft equals what serial sampling would have produced (keyed_sampling).
        use_draft = self._drafting(allow_draft, cancel_event)
        if logprobs:
            processors.append(Fp32LogitsProcessor())
        budget = None
        if thinking_budget is not None:
            from .thinking_budget import make_forced_close_criteria

            _tok = budget_tokenizer(self.processor, self.tokenizer)
            budget = make_forced_close_criteria(
                _tok,
                self.processor,
                int(thinking_budget),
                thinking_end_token=thinking_end_token,
                thinking_start_token=thinking_start_token,
                enable_thinking=True,
                prompt_preopens_thinking=prompt_preopens_thinking,
            )
        job = _Job(
            ids=ids,
            max_tokens=int(max_tokens),
            greedy=greedy,
            sampling=(
                None
                if greedy
                else RowParams(
                    float(temperature),
                    float(top_p),
                    int(top_k),
                    float(min_p),
                    seed,
                    float(xtc_probability or 0.0),
                    float(xtc_threshold or 0.0),
                    xtc_special_tokens,
                    float(typical_p if typical_p else 1.0),
                    int(mirostat or 0),
                    float(mirostat_tau),
                    float(mirostat_eta),
                )
            ),
            use_draft=use_draft,
            prompt_logprobs=prompt_logprobs,
            logprobs=bool(logprobs),
            top_logprobs=int(top_logprobs or 0) if logprobs else 0,
            processors=processors,
            guide=guide,
            ngram=bool(ngram),
            prompt_kwargs=prompt_kwargs,
            salt=apc_semantic_hash,
            seed=seed,
            cancel_event=cancel_event,
            stats=stats,
            priority=event_priority(cancel_event),
            subagent=getattr(cancel_event, "subagent", False),
            cache_plan=prompt_cache_plan,
            cache_store=bool(getattr(cancel_event, "cache_store", True)),
            client_echoes_reasoning=getattr(
                cancel_event, "client_echoes_reasoning", None
            ),
            budget=budget,
            first_delivery=first_delivery,
            adapter=adapter or None,
            cache_salt=cache_salt or None,
            speech_tap=speech_tap,
            load=current_load.get(),
            scope=lease_scope_now(),
        )
        job.allow_draft = driver_allow_draft(
            allow_draft,
            processors,
            logprobs,
            guide,
            xtc=bool(xtc_probability) or bool(mirostat),
            sampled=not greedy,
        )
        from .spec_eligibility import add_details

        add_details(
            stats,
            driver_draft_refusals(
                allow_draft, processors, logprobs, guide, sampling=job.sampling
            ),
        )
        stats.used_draft = use_draft
        stats.t_submit = time.perf_counter()
        with contextlib.suppress(Exception):
            # The gateway reaches the live stats through the cancel event it owns.
            cancel_event.run_stats = stats
        return job

    def iter_tokens(self, input_ids, **kw) -> Iterator[int]:
        """Yield generated token ids on a consumer thread (see ``_new_job`` for the keywords).

        Must not be called on the MLX executor thread when the runner has an
        executor: the driver needs that thread.
        """
        job = self._new_job(input_ids, **kw)
        stats = job.stats
        self._submit(job)
        try:
            while True:
                if self._executor is None:
                    # No executor (tests / direct use): drive inline.
                    while job.out.empty():
                        self._drive_slice(resubmit=False)
                item = job.out.get()
                if item is _DONE:
                    return
                if isinstance(item, BaseException):
                    raise item
                token, lp = item
                if lp is not None:
                    stats.last_logprob = lp
                yield token
        finally:
            # A consumer that stops early (stop string, max length reached on
            # its side, disconnect) releases its row at the next slice.
            job.abandoned = True

    async def aiter_tokens(self, input_ids, **kw) -> AsyncIterator[int]:
        """The same row, consumed on the event loop: no thread waits for the tokens, the driver's
        ``_emit`` wakes this coroutine (``call_soon_threadsafe``) when an item is queued."""
        job = self._new_job(input_ids, **kw)
        stats = job.stats
        loop = asyncio.get_running_loop()
        ready = asyncio.Event()

        def _wake() -> None:
            with contextlib.suppress(
                RuntimeError
            ):  # the loop closed: nobody is waiting
                loop.call_soon_threadsafe(ready.set)

        job.wake = _wake
        self._submit(job)
        try:
            while True:
                try:
                    item = job.out.get_nowait()
                except queue.Empty:
                    if self._executor is None:
                        self._drive_slice(
                            resubmit=False
                        )  # tests / direct use: drive inline
                        continue
                    ready.clear()
                    if job.out.empty():
                        await ready.wait()
                    continue
                if item is _DONE:
                    return
                if isinstance(item, BaseException):
                    raise item
                token, lp = item
                if lp is not None:
                    stats.last_logprob = lp
                yield token
        finally:
            job.abandoned = True

    def _emit(self, job: _Job, item: Any) -> None:
        """Hand one item to a job's consumer; exactly one terminal per job.

        Data past OUT_LIMIT (a consumer that stopped reading) ends the job with
        an error instead of growing without bound; the row is dropped at the
        next slice. Only the first DFlash stream token can wait for a bounded
        consumer handoff; ordinary data never blocks the executor thread.
        """
        if job.terminal:
            return
        if item is _DONE or isinstance(item, BaseException):
            job.terminal = True
        elif job.out.qsize() >= OUT_LIMIT:
            job.overflowed = job.terminal = job.abandoned = True
            item = RuntimeError(
                f"output queue exceeded {OUT_LIMIT} undelivered tokens; "
                "request cancelled"
            )
        # The vocabulary context is only an identity guard. Once a request ends,
        # retaining its Job also retains grammar/media/cache-plan state at idle.
        if job.terminal and self._vocab_owner is job:
            self._vocab_owner = None
        if isinstance(item, tuple) and item and isinstance(item[0], int):
            job.generated.append(item[0])
        job.out.put(item)
        if job.wake is not None:
            job.wake()
        if self.gc_guard is not None:
            self.gc_guard.first_token(id(job))
        # The first target token is already complete. Starting copy lookup now
        # can run a full cyclic collection while the SSE consumer still needs
        # the GIL. Give that consumer one bounded opportunity to deliver first.
        # No tensor, sampler or proposal state changes, including on timeout.
        if (
            isinstance(item, tuple)
            and job.stats.generated == 1
            and job.first_delivery is not None
            and not job.first_delivery_waited
            and job.allow_draft
            and job.use_draft
            and self.draft_kind == "dflash"
            and self._executor is not None
            and job.max_tokens > 1
        ):
            job.first_delivery_waited = True
            completed = job.first_delivery.wait(0.004)
            if not getattr(self, "_first_delivery_logged", False):
                self._first_delivery_logged = True
                logger.info(
                    "First-content handoff engaged (DFlash, 4ms bound, completed=%s)",
                    completed,
                )

    def _fail_all(self, exc: BaseException, *, failed: bool = True) -> None:
        """Detach failed work before waking consumers; their terminal means drained."""
        live = getattr(self.driver, "duplex", None)
        if live is not None:
            live.close(str(exc))
        with self._lock:
            pending, self._pending = self._pending, []
            drivers, self._driver_jobs = self._driver_jobs, {}
            self._driving = False
        for job in pending:
            # its restored arrays and disk lease would stay until another request reaches this runner
            with contextlib.suppress(Exception):
                self._restore_release(job)
        self.__dict__.pop("_restore_tickets", None)
        for job in drivers.values():
            if self.driver is not None:
                with contextlib.suppress(Exception):
                    (job.driver or self.driver).remove(job, failed=failed)
        for job in pending:
            self._emit(job, exc)
        for job in drivers.values():
            self._emit(job, exc)

    def fail_active(self) -> None:
        """The engine is unloading under running requests: end every queued and running one with an error (their
        consumers wait on a terminal with no timeout) and refuse later ones. On the MLX thread: it removes rows."""
        self._stopping = True
        # the rows are healthy: nothing of them failed, so their caches are kept for apc.close() to save
        self._fail_all(EngineStoppedError(_STOPPED), failed=False)

    def _has_work(self) -> bool:
        return bool(self._pending or self._driver_jobs or self.duplex_ready())

    def duplex_ready(self) -> bool:
        live = getattr(self.driver, "duplex", None)
        return bool(live is not None and live.ready)

    def wake_duplex(self) -> None:
        """A live row has another bounded advance; use the existing slice loop."""
        if self.__dict__.get("_stopping"):
            return
        with self._lock:
            claimed = self._claim_slice_locked()
        if claimed:
            self._resting = False
            self._schedule()
        else:
            self._wake()

    def add_duplex(self, row) -> None:
        """On the MLX thread: attach one persistent row and account its caches."""
        if self.__dict__.get("_stopping") or self.driver is None:
            raise EngineStoppedError(_STOPPED)
        live = self.driver.duplex
        if not self.__dict__.get("_duplex_registered"):
            self.register_ledger_source(
                f"duplex:{id(self):x}", lambda: live.nbytes, live.reclaim, order=15
            )
            self._duplex_registered = True
        live.add(row)
        row.admit = lambda: (
            self.ledger.admit(
                f"duplex:{id(row):x}",
                (256 << 20)
                if row.initialized
                else max(256 << 20, row.start_bytes - row.nbytes),
            ).admit
        )
        self.wake_duplex()

    def _submit(self, job: _Job) -> None:
        if self.__dict__.get(
            "_stopping"
        ):  # before activity(): a refused request keeps nothing awake
            self._emit(job, EngineStoppedError(_STOPPED))
            return
        self.ledger.idle().activity()
        if self.gc_guard is not None:
            self.gc_guard.begin(id(job))
        with self._lock:
            job.queued = job.last_service = time.perf_counter()
            self._pending.append(job)
            claimed = self._claim_slice_locked()
        if claimed:
            self._resting = False  # left by a rest whose requests are gone
            self._schedule()
        else:
            self._wake()

    def _active_jobs(self) -> int:
        return len(self._driver_jobs)

    def _driver_guide(self, job: _Job) -> bool:
        """The DFlash driver advances an invariant tool-call guide itself (free text drafts,
        the call's rows are masked); any other guide runs as a ToolCallProcessor row."""
        if self.driver is None:
            return False
        # Forced windows need a live guide even without a model drafter (generic
        # families and spec-off packed rows). Preserve the old option-off route.
        if not self.driver.can_draft:
            if not settings.get("YUNSHU_JUMP_FORWARD"):
                return False
            # top-n-sigma reads the unmasked distribution on the serial route;
            # moving its guide before that processor would change the candidate set.
            if any(
                isinstance(p, TokenMaskProcessor) and p._n_sigma for p in job.processors
            ):
                return False
        from .constrained_spec import driver_guide

        rest = [p for p in job.processors if not isinstance(p, Fp32LogitsProcessor)]
        return job.guide is not None and driver_guide(job.guide, job.logprobs, rest)

    def _admit(self, job: _Job, alone: bool) -> None:
        """Hand ``job`` to the round driver: every request of every model is a row in it (the packed
        Qwen3.5 / Flash-Next layer or the generic layer), one row or many, speculation on or off, with
        or without explicit cache seams. Rows it cannot draft for (processors, constraints,
        non-invariant guides) decode one token a round through their own processors; media prompts ride
        as their prompt features."""
        del alone
        if self.driver is None:
            raise RuntimeError("batch runner: no round driver was built for this model")
        hit_stages.begin(id(job))
        if self._decode_follows(job):
            # before this follow-up looks up its prefix: resume in place when the cache can
            # stand, else copy it into the APC as before
            with hit_stages.stage("standing"):
                # a background row never stands a reply (the slot is a person's): it is stored.
                # The two ways apart, because they cost very different amounts (SPEC-135:
                # `standing` was 98-575 ms of a warm turn and said nothing about which ran).
                if POLICY.is_background(job.priority):
                    with hit_stages.stage("stand_copy"):
                        self._flush_decode_cache()
                else:
                    with hit_stages.stage("stand_offer"):
                        stood = self._stand_decode_cache()
                    if not stood:
                        with hit_stages.stage("stand_copy"):
                            self._flush_decode_cache()

        job.stats.t_admit = time.perf_counter()
        job.stats.tracks_prefill_start = True
        job.stats.prefill_total = len(job.ids)
        job.stats.prefill_known = (
            False  # the driver learns the cache hit when the row is added
        )

        if job.guide is not None:
            driver_guide = self._driver_guide(job)
            if not driver_guide:
                job.use_draft = job.allow_draft = False
            # Preserve serial processor order: penalties / suppression first,
            # grammar next, fp32 reporting last.
            from .tool_call_grammar import ToolCallProcessor

            pos = len(job.processors) - int(job.logprobs)
            if not driver_guide:
                job.processors.insert(pos, ToolCallProcessor(job.guide))

        use_apc = self.apc_manager is not None
        if job.cache_plan is not None and job.cache_plan.get("writes") == []:
            use_apc = False
        if use_apc and self._apc_admit is not None:
            try:
                use_apc = bool(self._apc_admit(mx.array(job.ids)))
            except Exception as exc:
                logger.warning(
                    "APC admission check failed (%s); using APC",
                    type(exc).__name__,
                    exc_info=True,
                )
                fallbacks.record("apc_admit_failed", repr(exc))
        self._admit_driver(job, use_apc)

    # ── round driver ────────────────────────────────────────────────────
    #: prompt-kwarg keys a driver row consumes; any other non-None feature the model's
    #: ``get_input_embeddings`` produced (deepstack features, cross attention, ...) is not
    #: carried by the driver and must not be dropped silently
    _MEDIA_KWARGS_USED = frozenset({"inputs_embeds", "position_ids", "rope_deltas"})
    _MEDIA_KWARGS_FEATURES = frozenset(
        {
            "attention_mask_4d",
            "visual_pos_masks",
            "deepstack_visual_embeds",
            "per_layer_inputs",
            "cross_attention_states",
            "cross_attention_mask",
            "full_text_row_masked_out_mask",
            "decoder_inputs_embeds",
            "attention_mask",
            "pos_hw",
        }
    )

    def _media_request(self, job: _Job) -> dict:
        """The driver ``Request`` fields of a media prompt: its embeddings (visual features
        already scattered in), mRoPE positions and decode offset. Text prompts: nothing."""
        pkw = job.prompt_kwargs
        if pkw is None:
            return {}
        unsupported = sorted(
            k for k in self._MEDIA_KWARGS_FEATURES if pkw.get(k) is not None
        )
        if unsupported:
            config = getattr(self.model, "config", None)
            of = (
                config.get
                if isinstance(config, dict)
                else lambda k: getattr(config, k, None)
            )
            # the class is "Model" for every upstream family: the checkpoint's model type is what names it
            name = of("model_type") or type(self.model).__name__
            raise ValueError(
                f"round driver: prompt features {unsupported} are not carried by packed model {name}"
            )
        embeds = pkw.get("inputs_embeds")
        if embeds is None:
            return {}
        pos = pkw.get("position_ids")
        rd = pkw.get("rope_deltas")
        return {
            "key_ids": media_keys.prompt_keys(pkw),
            "span_keys": media_keys.span_scope(pkw),
            "embeds": embeds[0],
            "position_ids": None if pos is None else pos[:, 0, :],
            "rope_delta": 0
            if rd is None
            else int(round(float(rd.reshape(-1)[0].item()))),
        }

    def _generic_request(self, job: _Job) -> dict:
        """The driver ``Request`` fields of the generic layer: the model's prompt inputs. A media prompt
        brings its own (``prepare_media``); a text prompt gets what the stock generator feeds it, the
        model's ``get_input_embeddings`` of the prompt ids (some families add inputs of their own:
        positions, per-layer inputs). The row owns its model state, so nothing is cleared here."""
        pkw = job.prompt_kwargs
        if pkw is None:
            pkw = self.model.get_input_embeddings(
                mx.array(job.ids)[None], None, mask=None
            ).to_dict()
        keys, span = media_keys.prompt_keys(pkw), media_keys.span_scope(pkw)
        if keys is not None:  # the cache's ids, not inputs of the model
            cache_only = ("yunshu_key_ids", "yunshu_span_keys")
            pkw = {k: v for k, v in pkw.items() if k not in cache_only}
        return {
            "prompt_kwargs": pkw,
            "media": job.prompt_kwargs is not None,
            "key_ids": keys,
            "span_keys": span,
        }

    def _driver_extra_hash(self, job: _Job) -> int:
        """The APC namespace of a driver row: the model / processor identity (a media prompt's own
        salt), and for explicit cache seams their own numerical span plan, as the stock path keeps it."""
        salt = (
            job.salt
            if job.prompt_kwargs is not None and job.salt is not None
            else self.apc_semantic_hash or 0
        )
        if getattr(job, "adapter", None):
            # K/V computed under an adapter belong to that adapter's weights only (its content, not its name)
            import hashlib

            bank = getattr(
                getattr(self.model, "language_model", None), "row_adapters", None
            )
            digest = bank.adapter_digest(job.adapter) if bank is not None else None
            salt = int.from_bytes(
                hashlib.blake2b(
                    f"{salt}:lora:{job.adapter}:{digest or ''}".encode(), digest_size=8
                ).digest(),
                "little",
            )
        if getattr(job, "cache_salt", None):
            import hashlib

            salt = int.from_bytes(
                hashlib.blake2b(
                    f"{salt}:cache-salt:{job.cache_salt}".encode(), digest_size=8
                ).digest(),
                "little",
            )
        if job.cache_plan is not None:
            import hashlib

            salt = int.from_bytes(
                hashlib.blake2b(
                    f"{salt}:explicit-absolute-spans-v1".encode(), digest_size=8
                ).digest(),
                "little",
            )
        return int(salt)

    def _build_background_driver(self):
        """The background rows' driver: the main driver's recipe, prefix cache included, stepped only while nothing
        interactive is served. It takes the same layer family and init arguments (the prefill-only admission room), the
        same bound blocks, the same drafters and draft width, so its rows are admitted and drafted like the others."""
        from .round_driver.composed import ComposedLayer
        from .round_driver.driver import RoundDriver

        main = self.driver
        if main is None:
            raise RuntimeError("batch runner: no round driver was built for this model")
        layer = ComposedLayer(
            main.layer.adapter, main.lm, share_bound=main.layer, **main.layer.init_kw
        )
        driver = RoundDriver(
            self.model,
            layer=layer,
            plan=main.plan,
            drafter=self.drafter if self.draft_kind == "mtp" else self.head_drafter,
            dflash_drafter=self.drafter if self.draft_kind == "dflash" else None,
            plain_verify=self.drafter is None,
            stop_tokens=self.stop_tokens,
            chunk=main.chunk,
            row_drafters=main.row_drafters,
            max_draft=main.max_draft,
            apc=main._apc_manager,
            apc_plan=main._plan_manager,
            kv_format=main.kv_format,
        )
        driver.span_s = POLICY.BACKGROUND_SPAN_S
        return driver

    def _pace_background(self, driver: Any) -> None:
        """How long the background rows' next prefill step may be: short while somebody was here lately."""
        driver.span_s = (
            POLICY.BACKGROUND_AWAY_SPAN_S
            if POLICY.background_away(PRESENCE.quiet_s())
            else POLICY.BACKGROUND_SPAN_S
        )

    def _admit_driver(self, job: _Job, use_apc: bool) -> None:
        from .round_driver.driver import Request

        driver = self._driver_of(POLICY.is_background(job.priority))
        job.driver = driver
        self._hook(driver)
        # a grammar dead end fails this row, not the driver step (``_step_driver`` reads ``fault``)
        from .tool_call_grammar import ToolCallProcessor

        for proc in job.processors:
            if isinstance(proc, ConstraintProcessor | ToolCallProcessor):
                proc.isolate = True
        vocab = getattr(self.drafter, "_draft_vocab", None)
        if vocab is not None and driver.can_draft:
            vocab.skip_ids = self._media_token_ids
            # The reduced draft readout must cover this prompt's ids (the lane sets it at
            # every speculative start): a prompt's own tokens (code identifiers) are what its
            # continuation repeats. First row of an idle driver replaces the context; a row
            # joining running ones adds to it.
            with hit_stages.stage("vocab"):
                extra = (
                    vocab.add_context(job.ids)
                    if driver.rows
                    else vocab.set_context(job.ids)
                )
            logger.info("Round driver: draft vocabulary context +%s ids", extra)
        # the generic layer's rows always carry the model's prompt inputs (the generic admit stage requires them)
        layer = getattr(driver, "layer", None)
        generic_rows = bool(
            getattr(getattr(layer, "caps", None), "identity_logits", False)
        )
        media = self._generic_request(job) if generic_rows else self._media_request(job)
        if media and not generic_rows:
            logger.info(
                "Round driver: media prompt %d tokens, rope_delta %d",
                len(job.ids),
                media["rope_delta"],
            )
        if settings.get("YUNSHU_SERVE_LOG"):
            # content keys name each picture; a media prompt without them is told apart by its salt
            unnamed = (
                job.prompt_kwargs is not None
                and media_keys.prompt_keys(job.prompt_kwargs) is None
            )
            hashes = token_prefix.prefix_hashes(
                _keys(job), job.salt if unnamed else None
            )
            if hashes:
                job.stats.extra["prefix_hash"] = hashes
        t_add = time.perf_counter()
        # The request id reaches the cache events only through the APC's id queue for these
        # ids (``checkpoint_lengths`` pops it while the row plans its restore). Only a row that
        # plans checkpoints queues one, and the queue entry is dropped again after ``add``.
        request_id = job.stats.request_id
        linked = use_apc and driver.apc is not None and self.apc_manager is not None
        if linked:
            self.apc_manager.register_console_request(_keys(job), request_id)
        if linked:
            self.apc_manager.adopted_tokens = 0
        try:
            with ram_only(bool(job.__dict__.get("_prefetch_bypass"))):
                hit = driver.add(
                    Request(
                        **media,
                        ids=job.ids,
                        max_tokens=job.max_tokens,
                        sampling=job.sampling,
                        # the driver reads logprobs out in fp32 itself (``Request.logprobs``)
                        processors=[
                            p
                            for p in (job.processors or [])
                            if not isinstance(p, Fp32LogitsProcessor)
                        ],
                        prompt_logprobs=job.prompt_logprobs,
                        adapter=job.adapter,
                        speech_tap=job.speech_tap,
                        logprobs=job.logprobs,
                        top_logprobs=job.top_logprobs,
                        draft=job.allow_draft,
                        ngram=job.ngram,
                        guide=job.guide if self._driver_guide(job) else None,
                        budget=job.budget,
                        handle=job,
                        extra_hash=self._driver_extra_hash(job),
                        use_apc=use_apc,
                        cache_store=job.cache_store,
                        reference_only=getattr(job, "reference_only", False),
                        cache_plan=job.cache_plan,
                    )
                )
        finally:
            if linked:
                self.apc_manager.release_console_request(_keys(job), request_id)
        hit_stages.add("add", time.perf_counter() - t_add)
        hit_stages.mark("add_end")
        job.stats.latency_marks["apc_start"] = t_add
        job.stats.latency_marks["apc_end"] = time.perf_counter()
        self._vocab_owner = driver
        # ``t_admit`` stays what ``_admit`` set before the driver looked the prefix up (the cache
        # provenance record and the prefill-speed observation are measured from it)
        job.start = job.stats.t_prefill_start = time.perf_counter()
        job.stats.tracks_prefill_start = True
        hit = int(hit or 0)
        job.stats.cached_tokens = hit
        if getattr(job, "adopted_tokens", 0):
            self._settle_adoption(job)
        job.stats.prefill_total = len(job.ids) - hit
        job.stats.prefill_known = True
        job.stats.used_apc = use_apc
        # ``used_draft`` / ``spec_mode``: the driver's ``add`` said what the admitted row does (its eligibility may have
        # changed since the job was planned)
        if not job.stats.used_draft:
            job.stats.spec_mode = None
        if job.stats.used_draft:
            job.stats.spec_reason = "drafting"
            batch_draft = getattr(getattr(driver, "batch", None), "draft", None)
            block = getattr(getattr(batch_draft, "config", None), "block_size", None)
            job.stats.spec_block = int(block) if isinstance(block, int) else None
        else:
            job.stats.spec_reason = job.stats.spec_reason or (
                "request_ineligible" if not job.allow_draft else "no_drafter"
            )
        if not job.stats.used_draft:
            self._driver_plain_rows = getattr(self, "_driver_plain_rows", 0) + 1
            logger.info(
                "Round driver engaged without drafting (plain row #%d)",
                self._driver_plain_rows,
            )
        if (
            self._driver_jobs
        ):  # it shares the GPU with every job already running, and they with it
            for other in self._driver_jobs.values():
                other.contended = True
            job.contended = True
        self._driver_jobs[id(job)] = job

    def _hook(self, driver: Any) -> None:
        """What a driver asks the runner. For both alike: a row may come to one that has admitted none yet."""
        driver.finish_hook = self._driver_store_decode
        driver.relief = functools.partial(self._relieve, driver)
        driver.room_for = self._room_for
        driver.others = self._drivers
        if driver is self._background_driver:
            # also to a request held for memory that is no row: what a paused row gave up is meant for it
            driver.yields_to = lambda: self.driver.busy() or PRESENCE.memory_wanted()
        driver.reply_room = self._reply_room

    def _driver_of(self, background: bool) -> Any:
        """The driver a new row of this class joins."""
        if not background:
            return self.driver
        if self._background_driver is None:
            self._background_driver = self._build_background_driver()
        return self._background_driver

    def _follow_classes(self) -> None:
        """The user changed the class of a request (``WorkClass``): it counts from this slice on. A row moves to the other
        driver as it is, so a reply that can wait stops at its last token and goes on from there. Where the copy of
        its K/V has no room yet the row runs on in its driver and is asked again at the next slice."""
        for job in self._pending:
            job.priority = _priority_now(job)
        for job in list(self._driver_jobs.values()):
            job.priority = _priority_now(job)
            source = job.driver or self.driver
            target = self._driver_of(POLICY.is_background(job.priority))
            now = time.monotonic()
            if (
                source is target
                or now - job.moved_at < MOVE_EVERY_S
                or not self._room_to_move(job)
            ):
                continue
            self._hook(target)
            for driver in (source, target):
                # the queued tokens of all rows first: nothing that fails later may take them along
                self._deliver(driver.settle())
                self._fail_rows(driver)
            if id(job) not in self._driver_jobs:
                continue  # it ended with them
            try:
                if not source.hand_over(job, target):
                    continue
            except Exception as exc:
                logger.exception("a request could not change its class as it is")
                fallbacks.record("row_hand_over_failed", repr(exc))
                if device_failure(exc):
                    source.recovery.saw(exc)
                job.driver = target
                if not (device_failure(exc) and _gave_way(job)):
                    target.remove(job, failed=True)
                    self._driver_jobs.pop(id(job), None)
                    self._emit(job, exc)
                    continue
                # the row starts again in its new driver
            job.driver, job.moved_at = target, now
            self._vocab_owner = None  # the draft vocabulary follows the rows
            logger.info(
                "Request %s is %s now, after %d tokens",
                job.stats.request_id,
                POLICY.class_of(job.priority),
                len(job.generated),
            )

    def _room_to_move(self, job: _Job) -> bool:
        need = job.driver.moving_bytes(job)
        gate = self.__dict__.get("memory_gate")
        if not need or gate is None or (free := gate.available()) is None:
            return True
        if need <= free:
            return True
        if not job.__dict__.get("_move_waits"):
            job.__dict__["_move_waits"] = True
            logger.info(
                "Request %s changes its class when %.2f GiB are free",
                job.stats.request_id,
                need / (1 << 30),
            )
        return False

    def _fail_rows(self, driver: Any) -> None:
        """Answer the rows the driver ended alone (its failed prefill step); the others keep running."""
        failed, driver.failed = getattr(driver, "failed", ()), []
        for job, exc in failed:
            self._driver_jobs.pop(id(job), None)
            self._emit(job, exc)

    def _step_driver(self, primary: bool = False) -> None:
        for key, job in list(self._driver_jobs.items()):
            cancelled = job.cancel_event is not None and job.cancel_event.is_set()
            if job.abandoned or cancelled:
                with background_row(POLICY.is_background(job.priority)):
                    (job.driver or self.driver).remove(job)
                del self._driver_jobs[key]
                job.stats.finish_reason = "cancel" if cancelled else None
                engagement.count(
                    "cancel"
                )  # a client that disconnects (or stops reading) releases its row early
                self._cleanup_step(
                    job, "observe_prefill", lambda job=job: self._observe_prefill(job)
                )
                self._emit(job, _DONE)
        if not self._driver_jobs and not self.duplex_ready():
            prompt_ids.forget_others(())
            return
        events: list = []
        stepped: list = []
        for driver in (self.driver, self._background_driver):
            if driver is None:
                continue
            stands = (
                primary
                and not self._may_step(driver)
                and not (driver is self.driver and self.duplex_ready())
            )
            self._note_standing(driver, stands)
            if stands:
                continue
            vocab = getattr(self.drafter, "_draft_vocab", None)
            if (
                vocab is not None
                and driver.can_draft
                and self._vocab_owner is not driver
                and driver.rows
            ):
                vocab.set_context([t for row in driver.rows for t in row.req.ids])
                self._vocab_owner = driver
            if driver is self._background_driver:
                self._pace_background(driver)
            if getattr(self, "memory_gate", None) is not None:
                driver.chunk_gate = self._chunk_refusal
            with (
                self.driver_busy_meter.span(),
                background_row(driver is self._background_driver),
            ):
                events.extend(driver.step())
            stepped.append(driver)
            self._note_driver_prefill(driver)
        self._deliver(events)
        self._eval_held_reply()  # behind the reply's last token, which left just now
        for driver in stepped:
            self._fail_rows(driver)  # behind the tokens the same step had sent
        prompt_ids.forget_others(j.ids for j in self._driver_jobs.values())

    def _note_standing(self, driver: Any, stands: bool) -> None:
        """The time a row stands still for others is no speed of its own (``RunStats.stood_s``)."""
        now = time.perf_counter()
        for j in self._driver_jobs.values():
            if (j.driver or self.driver) is not driver:
                continue
            if stands:
                j.stands_since = j.stands_since or now
            elif j.stands_since:
                j.stood += now - j.stands_since
                j.stands_since = 0.0

    def _may_step(self, driver: Any) -> bool:
        """While interactive work is served, only a driver with an interactive row runs."""
        return any(
            (j.driver or self.driver) is driver and not POLICY.is_background(j.priority)
            for j in self._driver_jobs.values()
        )

    def _deliver(self, events: list) -> None:
        """Hand the tokens of a driver's step to their requests."""
        faulted: set[int] = set()
        for event in events:
            job = event.handle
            fault = getattr(event, "fault", None) or _row_fault(job)
            if fault is not None:
                # This row's grammar hit a dead end: its token is meaningless. Fail only
                # this request; the other rows keep decoding (as in the batch path).
                if id(job) not in faulted:
                    faulted.add(id(job))
                    if isinstance(fault, GrammarDeadEndError):
                        engagement.count("grammar_dead_end_isolation")
                    logger.warning(
                        "batch runner row failed (%s); other rows continue", fault
                    )
                    (job.driver or self.driver).remove(job)
                    self._driver_jobs.pop(id(job), None)
                    self._emit(job, fault)
                continue
            stats = job.stats
            if event.prompt_logprobs is not None:
                stats.prompt_logprobs = event.prompt_logprobs
            now = time.perf_counter()
            first = stats.generated == 0
            if first:
                stats.first_token_s = now - job.start
                stats.t_first = now
                stats.prefill_done = stats.prefill_total
                # per-request prefix-cache provenance (tier, lookup time) for ``x_yunshu.cache``
                self._cleanup_step(
                    job, "note_cache", lambda job=job: self._note_cache(job)
                )
            if not first:
                gap = max(0.0, now - stats.t_last - job.stood)
                _record_itl(gap)
                stats.note_gap(gap)
                stats.stood_s += job.stood
            job.stood = 0.0
            stats.t_last = now
            stats.generated += 1
            self._emit(job, (int(event.token), event.logprob))
            if first:
                stats.turn_stages = hit_stages.finish(
                    len(job.ids),
                    int(stats.cached_tokens or 0),
                    time.perf_counter() - now,
                    id(job),
                )
            if event.finish is not None:
                stats.finish_reason = event.finish
                stats.stopped_by = event.stopped_by
                self._driver_jobs.pop(id(job), None)
                # the storage tiers learn how fast prefill really is (a lone, long prefill counts)
                self._cleanup_step(
                    job, "observe_prefill", lambda job=job: self._observe_prefill(job)
                )
                self._emit(job, _DONE)
        if events:
            # the first tokens are out: evaluate the captured APC checkpoints now
            for driver in (self.driver, self._background_driver):
                if driver is not None:
                    with background_row(driver is self._background_driver):
                        driver.flush_checkpoints()

    def _cleanup_step(self, job: _Job, step: str, fn) -> bool:
        """Run one finish cleanup step; a raise is logged and counted, never propagated."""
        try:
            fn()
        except Exception:
            self.finish_cleanup_failures[step] = (
                self.finish_cleanup_failures.get(step, 0) + 1
            )
            logger.exception(
                "request %s: finish step %s failed; still publishing its terminal",
                getattr(job.stats, "request_id", None),
                step,
            )
            return False
        return True

    @staticmethod
    def _store_decode_cache(
        group: Any,
        job: _Job,
        caches=None,
        window_tail=None,
        salt=None,
        stand=False,
        owned=False,
    ) -> bool:
        """Store the cache the reply was decoded into, keyed by the prompt plus the tokens it holds:
        a follow-up that repeats the conversation then prefills only its new message
        (YUNSHU_NEXT_TURN_PREFILL=decode, user 2026-11-02). Fewer stored tokens than the cache
        holds never happens; a cache that disagrees with the emitted tokens is not stored."""
        coordinator = getattr(group.gen, "apc", None)
        reply = getattr(group, "reply_tokens", None)
        if reply is None:
            reply = list(_keys(job)) + list(job.generated)
        if coordinator is None or len(reply) <= len(job.ids) or not caches:
            logger.info("decode cache not stored: no APC, no caches or no reply tokens")
            return False

        offsets = {n for n in (_held_rows(c) for c in caches) if n is not None}
        tokens = reply
        if len(offsets) != 1:
            logger.info(
                "decode cache not stored: attention caches hold %s rows",
                sorted(offsets),
            )
            return False
        held = offsets.pop()
        if not len(job.ids) < held <= len(tokens):
            logger.info(
                "decode cache not stored: %d rows held for %d prompt + %d reply tokens",
                held,
                len(job.ids),
                len(tokens) - len(job.ids),
            )
            return False
        salt = int(job.apc_salt or 0) if salt is None else int(salt)
        if stand:
            # the follow-up is admitted now: hand it the live cache (no copies)
            offer = getattr(coordinator, "offer_standing", None)
            if offer is None:
                return False
            from mlx_vlm.apc import snapshot_prompt_cache_row

            from yunshu_engine.blocks import window_store

            with hit_stages.stage("snapshot"):
                rows = _own_row(caches) or snapshot_prompt_cache_row(
                    caches, 0, clone=False
                )
            if rows is None:
                return False
            with hit_stages.stage("offer"):
                offer(tokens[:held], rows, extra_hash=salt)
            with hit_stages.stage("window"):
                window = window_store.store_decode_window(
                    tokens[:held],
                    getattr(group, "window_salt", salt),
                    tail=window_tail,
                    target=getattr(group, "window_target", None),
                )
            logger.info(
                "decode cache standing for its follow-up: %d prompt + %d reply tokens "
                "(drafter window %s)",
                len(job.ids),
                held - len(job.ids),
                "stored" if window else "none",
            )
            return True
        store = getattr(coordinator, "store_decode_tail", None)
        if store is None:
            logger.info("decode cache not stored: the APC has no reply-cache store")
            return False
        t0 = time.perf_counter()
        # owned: the APC keeps ``caches`` as they are (a private cut-out copy), no second copy
        extra = {"owned": True} if owned else {}
        stored = store(tokens[:held], caches, extra_hash=salt, **extra)
        t1 = time.perf_counter()
        window = False
        if stored:
            from yunshu_engine.blocks import window_store

            # the drafter's context window that ends at this cache (DFlash lane)
            window = window_store.store_decode_window(
                tokens[:held],
                getattr(group, "window_salt", salt),
                tail=window_tail,
                target=getattr(group, "window_target", None),
            )
        t2 = time.perf_counter()
        logger.info(
            "decode cache %s for the next turn: %d prompt + %d reply tokens (drafter window "
            "%s; store %.1f ms, window %.1f ms)",
            "stored" if stored else "not stored",
            len(job.ids),
            held - len(job.ids),
            "stored" if window else "none",
            (t1 - t0) * 1000,
            (t2 - t1) * 1000,
        )
        return bool(stored)

    def _reasoning_tail_skipped(self, row: Any) -> bool:
        """No decode-tail store for a reply whose reasoning the client never sends back: its next
        prompt cannot reach the cache. Cache retention only; outputs are unchanged."""
        from . import decode_tail_policy as dtp

        if self.__dict__.get("processor") is None:
            return False  # no tokenizer for the think ids: keep the store, as before
        policy = self.__dict__.get("_think_ids")
        if policy is None:
            policy = self._think_ids = dtp.reasoning_token_ids(
                getattr(self.processor, "tokenizer", self.processor)
            )
        open_id, close_id = policy
        prompt = list(row.req.ids)
        generated = list(row.context[len(prompt) :])
        job = getattr(row.req, "handle", None)
        # the job is built before the router's reading arrives: the live cancel event holds it
        cancel = getattr(job, "cancel_event", None)
        echo = getattr(cancel, "client_echoes_reasoning", None)
        if echo is None:
            echo = getattr(job, "client_echoes_reasoning", None)
        if not dtp.skip_decode_tail(echo, prompt, generated, open_id, close_id):
            return False
        dtp.log_once(
            "reasoning_unechoed",
            "decode tail not stored: the client sends the history back without reasoning, so a "
            "reply whose content follows its reasoning cannot be reached by the next prompt",
        )
        stats = getattr(getattr(row.apc, "manager", None), "stats", None)
        if stats is not None:
            stats.record_reject(
                "decode_tail_reasoning", tokens=len(prompt) + len(generated)
            )
        return True

    def _drivers(self) -> list:
        return [d for d in (self.driver, self._background_driver) if d is not None]

    def _saw(self, exc: Exception) -> None:
        """A failure in a store beside the steps: a failed command concerns every row with queued work."""
        drivers = self._drivers()
        # one of them, which tells the others: the one in its step, else one with rows
        drivers.sort(key=lambda d: (not d.recovery.inside, not d.rows))
        for driver in drivers[:1]:
            driver.recovery.saw(exc)

    def _room_for(self, row: Any) -> bool:
        """Round driver hook: the host has the memory a paused row was admitted with."""
        gate = getattr(self, "memory_gate", None)
        room = None if gate is None else gate.available()
        need = int(getattr(row.req.handle, "mem_est", 0) or 0)
        return room is not None and need > 0 and need * (1 + ESTIMATE_MARGIN) < room

    def _relieve(self, driver: Any, oom: bool, again: bool) -> bool:
        """Round driver hook, after a step whose GPU work failed: give back what the rows can do without before they start
        again. The prefix cache holds the checkpoints they start from, so it goes only when a retry ran out of memory too.
        True: a background row was paused for them."""
        # a reply kept for later may hold arrays the failed step was still writing (a row that keeps its own caches hands
        # them over unevaluated): never stored, never pooled
        freed = self.held_decode_bytes()
        held = self.__dict__.pop("_decode_pending", None) is not None
        if not oom:
            return False
        if held:
            gc.collect()  # a cache held by a reference cycle is freed only by the cyclic collector
        if self.feature_store is not None:
            freed += int(self.feature_store.reclaim(1 << 62))
        shed = getattr(self.apc_manager, "shed_ram", None)
        if again and shed is not None:
            freed += int(shed(1 << 62))
        gate = getattr(self, "memory_gate", None)
        if gate is not None:
            gate.forget()
        logger.warning(
            "memory ran out in a step: %.2f GiB given back", freed / (1 << 30)
        )
        background = self._background_driver
        if background is None or background is driver:
            return False
        with background_row():
            return bool(background.recovery.give_way())

    def _reply_room(self, row: Any, nbytes: int) -> bool:
        """Whether to copy a finished row's K/V out while other rows wait on the step: the store would take the reply,
        the copy is short enough (``BESIDE_COPY_MAX_BYTES``), and the host has it free beyond the reserve and what
        running requests are still promised."""
        if self._reply_refusals(row):
            return False
        # a reply held now is stored when this one takes its place, which may copy it: the same bound
        # (a kept reply is dropped, not copied, when another takes its place)
        behind = 0 if self._reply_kept() else self.held_decode_bytes()
        if max(nbytes, behind) > BESIDE_COPY_MAX_BYTES:
            engagement.count("reply_cache_copy_too_long")
            return False
        gate = getattr(self, "memory_gate", None)
        if gate is None:
            return True
        gate.forget()  # the last reading may predate another row's copy
        room = gate.available()
        if room is None:
            return True
        # the finished row is still counted for the tokens it will now never write
        job = row.req.handle
        others = max(0, self.ledger.committed_bytes() - self._committed_bytes([job]))
        return bool(nbytes <= room - others - gate.reserve)

    def _reply_refusals(self, row: Any) -> list[str]:
        """Why the reply store would not take this row's cache, asked before anything is copied."""
        job = row.req.handle
        if (
            settings.get("YUNSHU_NEXT_TURN_PREFILL") != "decode"
            or row.apc is None
            or not row.req.use_apc
        ):
            return ["the prefix cache is off for this reply"]
        if self._reasoning_tail_skipped(row):
            return ["reasoning the client does not send back"]
        return [
            why
            for why, bad in (
                ("cache_store off", not row.req.cache_store),
                ("overflowed", bool(getattr(job, "overflowed", False))),
                (
                    "a background reply, and a conversation's reply is held",
                    POLICY.is_background(getattr(job, "priority", 0))
                    and self._holds_interactive_reply(),
                ),
                (
                    # int8 reply caches are not handed to the follow-up (its turn-2 output was
                    # wrong); the prefix cache stays bf16 and the follow-up re-prefills the reply
                    "int8 KV",
                    getattr(getattr(job, "driver", None), "kv_format", "bf16")
                    == "int8",
                ),
                (
                    # lossy quantized KV (auto / 2-4 bit) never enters the lossless prefix-cache namespace
                    "quantized KV",
                    bool(getattr(row, "kv_quantized", False)),
                ),
                ("no reply tokens", len(row.context) <= len(row.req.ids)),
            )
            if bad
        ]

    def _driver_store_decode(self, row: Any) -> bool:
        """Round driver hook: a row of a driver leaves finished, its K/V in its own
        caches (the driver's rows never reach ``_finish``). The same deferred store as the
        speculative lane's. True: the store holds the buffers, the driver must not pool them (the
        flush offers them)."""
        job = row.req.handle
        skip = self._reply_refusals(row) or [
            why
            for why, bad in (
                ("MTP batch row", row.cache is None),
                (
                    "MTP head row without its head cache",
                    bool(
                        row.drafting
                        and getattr(job.driver, "dflash", None) is None
                        and job.driver.layer.decode_caches(job.driver, row) is None
                        and getattr(row, "head_cache", None) is None
                    ),
                ),
            )
            if bad
        ]
        if skip:
            logger.info("decode cache not stored: %s", ", ".join(skip))
            return False
        group = SimpleNamespace(
            gen=SimpleNamespace(apc=row.apc),
            driver_salt=int(row.salt or 0),
            # the key, from the row itself: this step's tokens reach the job only after the driver returns, and
            # another row ending in the same step stores this reply before that
            reply_tokens=list(
                row.req.ids if row.req.key_ids is None else row.req.key_ids
            )
            + list(row.context[len(row.req.ids) :]),
        )
        if getattr(getattr(job, "driver", None), "dflash", None) is not None:
            # the drafter window is keyed by the target too (window_store.target_salt)
            group.window_salt, group.window_target = job.driver.window_salt(
                group.driver_salt
            )
        # a Flash-Next head row stores its head's KV beside the target's (the drafting salt's layout)
        caches = (
            job.driver.layer.decode_caches(job.driver, row) if row.drafting else None
        )
        if caches is None and getattr(row, "head_cache", None) is not None:
            caches = list(row.cache) + list(
                row.head_cache
            )  # the packed MTP batch's row
        # sliding-window layers store in one ring layout, whether the reply decoded plain or in windows
        from .round_driver import generic

        caches = generic.canonical_reply_cache(caches or list(row.cache))
        self._defer_decode_cache(group, job, caches=caches)
        return self._decode_pending_job() is job

    def _decode_pending_job(self):
        pending = self.__dict__.get("_decode_pending")
        return pending[1] if pending is not None else None

    def _defer_decode_cache(self, group: Any, job: _Job, caches=None) -> None:
        """Hold the finished reply's cache instead of copying it into the APC now: the copy
        (~45 ms at 8K) ran ahead of whatever request came next, so the same prompt sent again
        waited for it (8K warm TTFT 20 -> 58 ms). It is stored when the next request is this
        conversation's follow-up (before its lookup) or when the runner goes idle."""
        from yunshu_engine.blocks import window_store

        if self._reply_kept() and POLICY.is_background(getattr(job, "priority", 0)):
            # the slot keeps a person's reply for their follow-up: a background reply is stored as if there were none
            slot = self.__dict__.pop("_decode_pending")
            self._decode_pending = (
                group,
                job,
                list(caches),
                window_store.take_decode_tail(),
            )
            try:
                self._flush_decode_cache(stand=False)
            finally:
                self._decode_pending = slot
            return
        if self.__dict__.get("_decode_pending") is not None:
            # A newer reply finished before the runner went idle: the older one is stored
            # now. Dropping it (as before 2026-11-09) made a follow-up restore its reply when
            # it ran alone but re-prefill it when another reply finished first, and decode
            # state and a re-prefill differ in the last bits: concurrent != solo output.
            if self._reply_kept():
                # the store refused it once already: it goes without being offered again
                self.discard_held_decode()
            else:
                logger.info("decode cache stored early: a newer reply finished first")
                # no standing copy: the newer reply takes the standing slot right after
                self._flush_decode_cache(stand=False)
        coordinator = getattr(group.gen, "apc", None)
        if (
            coordinator is not None
            and hasattr(coordinator, "take_standing")
            and not POLICY.is_background(getattr(job, "priority", 0))
        ):
            unclaimed = (
                coordinator.take_standing()
            )  # a standing cache no follow-up claimed
            if unclaimed is not None:
                from .kernels.buffer_cache import offer_restore_buffers

                with contextlib.suppress(Exception):
                    offer_restore_buffers(unclaimed[1])
        pending = (group, job, list(caches), window_store.take_decode_tail())
        self._decode_pending = pending
        self._eval_due = True  # once this step's tokens are out (``_eval_held_reply``)
        # The timer holds only this token: closing over ``pending`` kept the reply's whole cache list alive until
        # the timer fired, so a release inside that window freed nothing.
        self._decode_token = object()
        self._arm_decode_timer()

    def _eval_held_reply(self) -> None:
        """What the last decode step left unevaluated in a held reply's caches is computed now, with nobody waiting:
        the follow-up's hand-over waited 75 ms for it at 150K tokens on Qwen4. All of each cache's state: an
        indexer's arrays are no K/V buffers, and are the ones still lazy."""
        if not self.__dict__.pop("_eval_due", False):
            return
        pending = self.__dict__.get("_decode_pending")
        if pending is None:
            return
        try:
            from mlx.utils import tree_flatten

            lazy: list = []
            for c in pending[2]:
                for item in tree_flatten(getattr(c, "state", None)):
                    value = item[1] if isinstance(item, tuple) else item
                    if isinstance(value, mx.array):
                        lazy.append(value)
            if lazy:
                mx.async_eval(*lazy)
        except Exception as exc:
            # the arrays are broken: the reply is held no longer, and its buffers go to nobody
            self.__dict__.pop("_decode_pending", None)
            fallbacks.record("apc_store_failed", repr(exc))
            logger.warning(
                "held reply cache dropped: its evaluation failed", exc_info=True
            )
            self._saw(exc)

    def _arm_decode_timer(self) -> None:
        """Ask for the idle store of the held reply in ``DECODE_STORE_IDLE_S``."""
        executor = getattr(self, "_executor", None)
        if executor is None:
            return
        import threading

        token = self.__dict__.get("_decode_token")

        def _schedule() -> None:
            held = self.__dict__.get("_decode_pending")
            if held is None or self.__dict__.get("_decode_token") is not token:
                return  # released, stored or replaced meanwhile
            with contextlib.suppress(RuntimeError):  # the executor shut down meanwhile
                executor.submit(self._flush_decode_cache_if_idle, held)

        timer = threading.Timer(DECODE_STORE_IDLE_S, _schedule)
        timer.daemon = True
        timer.start()

    def _reply_kept(self) -> bool:
        """Whether the held reply is one the store refused for room: it stays for its follow-up (B-641)."""
        token = self.__dict__.get("_decode_kept_token")
        return (
            self.__dict__.get("_decode_pending") is not None
            and token is not None
            and token is self.__dict__.get("_decode_token")
        )

    def _keep_reply(self, pending: tuple) -> None:
        """Hold a refused reply until its follow-up, a newer reply, memory pressure or too long a wait takes it."""
        self._decode_pending = pending
        self._decode_token = self._decode_kept_token = token = object()
        ttl = float(settings.get("YUNSHU_APC_CONVERSATION_IDLE_S"))
        if self.held_decode_bytes() > KEPT_REPLY_LARGE_BYTES:
            ttl = min(ttl, KEPT_REPLY_LARGE_S)
        executor = self.__dict__.get("_executor")
        if executor is None:
            return
        runner = weakref.ref(self)

        def _expire() -> None:
            me = runner()
            if me is None:
                return
            with contextlib.suppress(RuntimeError):  # the executor shut down meanwhile
                executor.submit(me._drop_kept_reply, token)

        timer = threading.Timer(ttl, _expire)
        timer.daemon = True
        timer.start()

    def _drop_kept_reply(self, token: object) -> None:
        """On the MLX thread: no follow-up came in time."""
        if self._reply_kept() and self.__dict__.get("_decode_kept_token") is token:
            logger.info("decode cache kept for a follow-up released: none came")
            self.release_held_decode()

    def held_decode_bytes(self) -> int:
        """Bytes of the finished reply's cache held for its follow-up (0 when none)."""
        pending = self.__dict__.get("_decode_pending")
        if pending is None:
            return 0
        from .round_driver.contracts import cache_buffers

        total = 0
        for c in pending[2]:
            # the real arrays (keys / values / scales / state): a cache type without an ``nbytes`` counts them too
            n = sum(int(getattr(a, "nbytes", 0) or 0) for a in cache_buffers([c]))
            total += n or int(getattr(c, "nbytes", 0) or 0)
        return total

    def retained_reply_bytes(self) -> int:
        """The one reply held before or after its idle store, available to memory admission.

        Standing arrays already exist: they are reclaimable, but owe no handover
        copy. Keep that distinction from ``held_decode_bytes`` / ``handover_bytes``.
        """
        from .round_driver.contracts import cache_buffers

        standing = getattr(getattr(self, "apc_manager", None), "_standing", None)
        if standing is None:
            return self.held_decode_bytes()
        pending = self.__dict__.get("_decode_pending")
        caches = list(standing[1]) + ([] if pending is None else list(pending[2]))
        seen: set[int] = set()
        total = 0
        for a in cache_buffers(caches):
            if id(a) not in seen:
                seen.add(id(a))
                total += int(a.nbytes)
        return total

    def reclaim_judged(self, reclaim: Callable[[int], int], want: int) -> int:
        """A cache shed asked for from outside the runner, under the same judgment as its own pressure path
        (``_judge_last_shed``): after a shed that freed nothing the cache is left alone for a while."""
        now = time.monotonic()
        self._judge_last_shed(now)
        if now < self._shed_stalled_until:
            return 0
        active = mx.get_active_memory()
        freed = int(reclaim(want))
        if freed:
            self._shed_check = (freed, active, now)
        return freed

    def register_ledger_source(
        self, owner: str, nbytes, reclaim, *, order: int, coming=None
    ) -> None:
        """List one of this runner's caches in the ledger (counted as room, given back on demand); dropped on close."""
        self.ledger.register_source(
            owner,
            "cache",
            nbytes,
            evictable=True,
            reclaim=reclaim,
            order=order,
            coming=coming,
        )
        self._ledger_owners.append(owner)

    def register_committed_source(self, owner: str) -> None:
        self.ledger.register_committed_source(owner, self.committed_now)
        self._committed_owner = owner
        self.ledger.register_running_source(
            owner,
            lambda: bool(
                self.__dict__.get("_driver_jobs")
                or self.__dict__.get("_admitting")
                or self.duplex_ready()
                or any(not t.ended for t in self.__dict__.get("_restore_tickets", ()))
            ),
        )
        self.ledger.register_yieldable(owner, self.background_bytes)

    def close(self) -> None:
        """On the MLX thread: stop idle timers and drop held/standing reply caches and their ledger registrations."""
        self._stopping = True  # a request that arrives from here on is told to retry, not handed to no driver
        live = getattr(self.driver, "duplex", None)
        if live is not None:
            live.close("Duplex model unloaded; start a new session")
        if (stop := self.__dict__.get("_pressure_stop")) is not None:
            stop.set()
        self.ledger.remove_busy_source(self._busy_token)
        self.ledger.unregister_idle_releaser(self._idle_owner)
        for owner in self._ledger_owners:
            self.ledger.unregister_source(owner)
        if (committed := self.__dict__.pop("_committed_owner", None)) is not None:
            self.ledger.unregister_committed_source(committed, self.committed_now)
            self.ledger.unregister_running_source(committed)
            self.ledger.unregister_yieldable(committed)
        self._ledger_owners.clear()
        self.__dict__.pop(
            "_decode_pending", None
        )  # references only; the caller clears the buffer pool on the MLX thread
        # SPEC-33: unload must release the model. The admission wiring stores bound methods across
        # objects -- runner_build wires the gate to this runner's held_decode_bytes and the APC
        # manager's resident_bytes, the manager back to the gate's apc_reserve_bytes as its reserve
        # policy, and this runner to the engine's budget recheck, the round drivers and the model --
        # and engine.stop() drops only the engine's own attributes. The cycle that forms survived
        # gc.collect() in the SPEC-33 probe (a root below the Python object graph keeps one node
        # alive, and the model dangles off the runner), so close() severs every pin itself: the
        # wiring is rebuilt on the next load and admission ends with this engine, so the model
        # becomes unreachable no matter which node of the cycle a root holds.
        gate = self.memory_gate
        if gate is not None:
            gate.held_release = lambda: 0
            gate.apc_resident = lambda: 0
        apc = self.apc_manager
        if apc is not None:
            apc.__dict__.pop("_standing", None)
            apc.reserve_policy = None
        self.memory_gate = None
        self.apc_manager = None
        self._apc_budget_recheck = None
        self.driver = None
        self._background_driver = None
        self._vocab_owner = None
        # whatever is still queued or running gets its terminal here: the driver is gone, so nothing else will
        if self.__dict__.get("_pending") or self.__dict__.get("_driver_jobs"):
            self._fail_all(EngineStoppedError(_STOPPED))
        self.drafter = None
        self.head_drafter = None
        self.__dict__.pop("native_speaker", None)
        self.model = None
        # both reach the engine, and a job left over from a slice can still hold this runner
        self._apc_admit = None
        self.inflight = lambda: 0

    def release_held_decode(self) -> int:
        """Drop the held reply cache so its memory is free now (no store, no buffer pooling); returns its bytes.
        For a background request a conversation's reply is stored instead of dropped: its next turn needs it."""
        if (
            on_background_row()
            and self._holds_interactive_reply()
            and not self._reply_kept()  # it was refused: storing it again frees nothing
        ):
            self._flush_decode_cache()
            return 0
        freed = self.retained_reply_bytes()
        manager = getattr(self, "apc_manager", None)
        if manager is not None:
            manager.__dict__.pop("_standing", None)
        pending = self.__dict__.pop("_decode_pending", None)
        if pending is not None:
            import gc

            import mlx.core as mx

            refs = _weak_refs(pending[2])
            del pending
            gc.collect()  # a cache held by a reference cycle is freed only by the cyclic collector
            mx.clear_cache()
            names = _holders_of(
                refs
            )  # a census of what still references the reply's cache after the runner let go
            if names is not None:
                logger.warning(
                    "held reply cache still referenced after the release: %d of %d cache(s) alive (%.2f GiB); holders: %s",
                    names[0],
                    len(refs),
                    freed / (1 << 30),
                    ", ".join(names[1]) or "containers only",
                )
        return freed

    def discard_held_decode(self) -> bool:
        """Drop the finished reply's cache held for its follow-up (the idle timer would store it into the APC ~1 s
        after the request, repopulating a cache the console just cleared); True when one was held. On the MLX
        thread, like every store."""
        pending = self.__dict__.pop("_decode_pending", None)
        if pending is None:
            return False
        from .kernels.buffer_cache import offer_restore_buffers

        with contextlib.suppress(Exception):
            offer_restore_buffers(pending[2])
        return True

    def handover_bytes(self) -> int:
        """Bytes the finished reply's store into the prefix cache still has to allocate: a clone as big as the held
        reply cache, owed from the reply's end (held, or its store waiting for the SSD writer) until the store returns.
        The writer's own pending arrays are already allocated, so the live host reading counts them; this is the part
        that is not."""
        # (a reply the store refused owes no copy: it is memory in use, which its ledger source gives back)
        held = 0 if self._reply_kept() else self.held_decode_bytes()
        return held + int(self.__dict__.get("_decode_store_bytes", 0))

    def _flush_decode_cache(
        self, stand: bool = True, keep_refused: bool = False
    ) -> None:
        """Store the held reply into the prefix cache; ``stand``: and leave it standing for its follow-up.
        ``keep_refused``: a reply the store does not take stays held."""
        held = self.held_decode_bytes()
        pending = self.__dict__.pop("_decode_pending", None)
        if pending is None:
            return
        group, job, caches, tail = pending
        staged = owned = kept = False
        # an earlier store's "no room" must not keep this reply (it may be one that can never resume)
        manager = getattr(
            getattr(getattr(group, "gen", None), "apc", None), "manager", None
        )
        if manager is not None:
            manager.last_store_refusal = None
        self._decode_store_bytes = held
        try:
            # the standing slot is a person's: a background reply is only stored (B-541)
            plan = (
                None
                if POLICY.is_background(getattr(job, "priority", 0))
                else _standing_plan(caches)
            )
            owned = plan == "copy"
            if stand and owned:
                # The owned store allocates no snapshot; its one owed copy will
                # stand with spare rows. Reserve that growth while other hosts
                # can still ask the ledger for room during the idle store.
                self._decode_store_bytes += sum(
                    int(a.nbytes) * STANDING_ROOM // max(1, a.shape[-2])
                    for c in caches
                    for a in (getattr(c, "keys", None), getattr(c, "values", None))
                    if a is not None
                )
            with background_row(POLICY.is_background(getattr(job, "priority", 0))):
                stored = self._store_decode_cache(
                    group,
                    job,
                    caches=caches,
                    window_tail=tail,
                    salt=getattr(group, "driver_salt", None),
                    **({"owned": True} if owned else {}),
                )
            owned = owned and bool(stored)
            if stand and stored and plan is not None:
                staged = _stage_standing(group, job, caches, copy=owned)
            # Refused (over the RAM budget with an SSD copy that is not old enough to write again): dropping it
            # would make each turn of this conversation read a longer tail from that copy. It costs nothing that was
            # not held already, and memory admission or a newer reply takes it (B-641)
            if (
                keep_refused
                and not stored
                and not POLICY.is_background(getattr(job, "priority", 0))
                and _refused_for_room(getattr(group.gen, "apc", None))
                # the follow-up resumes these very arrays: a state gone non-finite is let go (the store may have
                # said "no room" before it looked)
                and recurrent_state_finite(caches)
            ):
                self._keep_reply(pending)
                kept = True
                logger.info(
                    "decode cache kept for its follow-up: the prefix cache has no room for it"
                )
        except Exception as exc:  # an optimisation only: the next turn re-prefills
            from . import fallbacks

            fallbacks.record("apc_store_failed", repr(exc))
            logger.warning("deferred decode-cache store failed", exc_info=True)
            if not stand:
                # an early store runs inside a step, beside rows whose next step is queued: their driver hears of it
                if device_failure(exc):
                    raise
            self._saw(exc)
        finally:
            self._decode_store_bytes = 0
            from .kernels.buffer_cache import offer_restore_buffers

            # buffers the APC took (owned) are its own: never pooled for overwriting
            if not staged and not owned and not kept:
                with contextlib.suppress(Exception):
                    offer_restore_buffers(caches)

    def _stand_decode_cache(self) -> bool:
        """Hand the held reply's cache to its follow-up's lookup as is (TensorFold's standing
        slot): no APC store copy, no restore copy. Its buffers then belong to the follow-up,
        so they are not offered back to the restore pool."""
        pending = self.__dict__.pop("_decode_pending", None)
        if pending is None:
            return False
        group, job, caches, tail = pending
        try:
            if self._store_decode_cache(
                group,
                job,
                caches=caches,
                window_tail=tail,
                salt=getattr(group, "driver_salt", None),
                stand=True,
            ):
                return True
        except Exception as exc:  # fall back to the copy
            logger.warning("standing decode cache failed", exc_info=True)
            from . import fallbacks

            fallbacks.record("apc_standing_failed", lambda exc=exc: repr(exc))
            # the offer may already hold the live buffers: the copy path hands them to the restore
            # pool, so the standing slot must not keep pointing at them (a restore would write into it)
            take = getattr(getattr(group.gen, "apc", None), "take_standing", None)
            if take is not None:
                with contextlib.suppress(Exception):
                    take()
            self._saw(exc)
        self._decode_pending = pending
        return False

    def _decode_follows(self, job: _Job) -> bool:
        """``job`` continues the held reply (its prompt holds the reply's first token)."""
        pending = self.__dict__.get("_decode_pending")
        if pending is None:
            return False
        prev = pending[1]
        # weakly: the held reply holds its job, that job its own memo of the reply before it, and so on -- a strong
        # reference here kept every earlier turn's K/V of a conversation alive (12-23)
        memo = job.__dict__.get("_follows")
        if memo is None or memo[0]() is not prev:
            head = list(_keys(prev)) + list(prev.generated[:1])
            follows = (
                # another salt or adapter cannot read this reply: it must not leave it standing for itself
                getattr(job, "cache_salt", None) == getattr(prev, "cache_salt", None)
                and getattr(job, "adapter", None) == getattr(prev, "adapter", None)
                and len(_keys(job)) > len(head)
                and list(_keys(job)[: len(head)]) == head
            )
            memo = job.__dict__["_follows"] = (weakref.ref(prev), follows)
        return memo[1]

    @staticmethod
    def _stopped(job: _Job) -> bool:
        return job.abandoned or (
            job.cancel_event is not None and job.cancel_event.is_set()
        )

    def _observe_prefill(self, job: _Job) -> None:
        """Tell the storage tiers how fast prefill really is (their cost model compares a
        restore against it); only a request that prefilled alone and a lot counts."""
        if POLICY.is_background(job.priority):
            return  # paused rows would teach the cache's cost model a wrong prefill speed
        disk = getattr(self.apc_manager, "disk", None)
        observe = getattr(disk, "observe_prefill", None)
        st = job.stats
        cost = getattr(self.apc_manager, "media_restore_cost", None)
        if (
            cost is not None
            and getattr(job, "prompt_kwargs", None) is not None
            and st.t_first
            and st.t_admit
            and self._active_jobs() == 0
            and not job.contended
        ):
            reloaded = (st.cache_reload_ms or 0.0) / 1000.0
            cost.observe(
                len(job.ids), st.cached_tokens, st.t_first - st.t_admit - reloaded
            )
        if (
            observe is None
            or not st.t_first
            or not st.t_admit
            or self._active_jobs() > 0
            or job.contended
        ):
            return
        reload_s = (st.cache_reload_ms or 0.0) / 1000.0
        # tokens computed this request: the prompt minus what the cache served (prefill_total
        # can still count the cached ones while the prompt is being processed)
        fresh = len(job.ids) - st.cached_tokens
        observe(fresh, st.t_first - st.t_admit - reload_s)

    def _note_cache(self, job: _Job) -> None:
        """Record the tier and lookup time of ``job``'s prefix-cache hit (per-request
        provenance in ``x_yunshu.cache``)."""
        mgr = self.apc_manager
        take = getattr(mgr, "take_lookup", None)
        if take is None or job.stats.cache_tier is not None:
            return
        rec = take(len(job.ids), job.stats.cached_tokens, since=job.stats.t_admit)
        if rec is not None:
            job.stats.cache_reason = "hit" if rec.cached else "no_reusable_prefix"
            job.stats.cache_tier = rec.tier
            job.stats.cache_reload_ms = rec.ms
            job.stats.cache_device = rec.device
            job.stats.latency_marks["prefill_start"] = rec.t

    def _note_driver_prefill(self, driver=None) -> None:
        """Publish prefill progress of the round driver's rows."""
        try:
            for row in (driver or self.driver).rows:
                st = row.req.handle.stats
                stood = getattr(row, "stood_s", 0.0)
                if stood:
                    st.wait_s = stood
                if st.t_first == 0.0:
                    st.prefill_done = min(row.done - row.hit, st.prefill_total)
                    if st.prefill_done >= st.prefill_total and not st.t_prefill_end:
                        st.t_prefill_end = time.perf_counter()
        except Exception:
            # harmless: prefill progress telemetry only
            logger.debug("driver prefill progress unavailable", exc_info=True)

    def memory_held(self) -> int:
        """Requests waiting in the queue for memory headroom right now."""
        with self._lock:
            return sum(1 for j in self._pending if j.stats.queue_reason == "memory")

    def phase_counts(self) -> dict[str, int]:
        """Requests by phase right now: waiting for admission, prefilling, decoding."""
        with self._lock:
            queued = len(self._pending)
        jobs = list(self._driver_jobs.values())
        prefill = sum(1 for j in jobs if not j.stats.t_first)
        return {"queued": queued, "prefill": prefill, "decode": len(jobs) - prefill}

    def live_kv_bytes(self) -> tuple[int, int] | None:
        """``(held, idle)`` bytes of the KV / state the rows hold now, over the interactive and the background driver (each reads
        array metadata only); None while there is no driver or a driver's read raced a step."""
        total = idle = 0
        drivers = [d for d in (self.driver, self._background_driver) if d is not None]
        if not drivers:
            return None
        for d in drivers:
            got = d.live_kv_bytes()
            if got is None:
                return None
            total += got[0]
            idle += got[1]
        return total, idle

    def busy_snapshot(self) -> dict:
        """Cumulative GPU-busy accounting: all slices and the round driver's share."""
        return {
            "slices": self.busy_meter.snapshot(),
            "round_driver": self.driver_busy_meter.snapshot(),
        }

    def _job_salts(self, job: _Job) -> list[int]:
        """The APC namespaces this job's row can read."""
        driver = getattr(self, "driver", None)
        if driver is None:
            return []
        extra = int(self._driver_extra_hash(job))
        return [
            driver.apc_salt(extra, d, n)
            for n in ((False, True) if job.ngram else (False,))
            for d in (True, False)
        ]

    def _bill_adoption(self, job: _Job) -> None:
        """SPEC-67 B2: the protected resident tip the lookup will adopt in place is not allocated again, so it comes off the
        estimate. Re-probed on every admission check: a held job's tip can be evicted, taken by another request or have its
        SSD write pending by the time the job is admitted, and then nothing is discounted."""
        if getattr(job, "adopt_saved", 0):
            job.mem_est += job.adopt_saved
            job.adopt_saved = job.adopted_tokens = 0
        probe = getattr(
            getattr(self, "apc_manager", None), "adoptable_protected_prefix", None
        )
        if probe is None or not getattr(job, "use_apc", True):
            return
        state = getattr(self.apc_manager, "adoption_state", None)
        now = state() if state is not None else None
        if now is None or getattr(job, "adopt_state", None) != now:
            # a salted request adopts only from its own namespaces; unsalted ones keep the salt-blind probe
            # this row's own namespaces, salted or not: another tenant's checkpoint is not this request's to adopt
            job_salts = getattr(self, "_job_salts", None)
            salts = job_salts(job) if job_salts is not None else None
            job.adopt_probe = (
                probe(_keys(job), salts=salts) if salts else probe(_keys(job))
            )
            job.adopt_state = now
        tn, tbytes = job.adopt_probe
        if not (tn and tbytes):
            return
        job.adopt_saved = min(tbytes, job.mem_est)
        job.adopted_tokens = tn
        job.mem_est -= job.adopt_saved
        logger.info(
            "Memory admission: %d of %d prompt tokens will be adopted in place from the protected resident tip (%.2f GiB not billed)",
            tn,
            len(job.ids),
            tbytes / (1 << 30),
        )

    def _settle_adoption(self, job: _Job) -> None:
        """After the lookup: bill back a discount the lookup did not use."""
        adopted = getattr(self.apc_manager, "adopted_tokens", 0)
        if job.adopted_tokens and adopted:
            job.adopted_tokens = adopted
            engagement.count("memory_admission_adopted")
            return
        job.mem_est += job.adopt_saved
        job.adopt_saved = job.adopted_tokens = 0

    def _reference_pad_bytes(self, job: _Job, gate: Any) -> int:
        """What the reference checkpoint's next-turn headroom adds at the row's end: the headroom rows and one layer's second
        buffer (the layers are padded one at a time). Nothing when the padded checkpoint cannot stay in the RAM tier."""
        from .round_driver.driver import REFERENCE_HEADROOM_TOKENS

        budget = getattr(getattr(self, "apc_manager", None), "memory_max_bytes", None)
        padded = (len(job.ids) + REFERENCE_HEADROOM_TOKENS) * gate.kv_per_token
        if budget is not None and padded > budget:
            return 0
        return int((REFERENCE_HEADROOM_TOKENS + len(job.ids) // 8) * gate.kv_per_token)

    def _committed_bytes(self, running: list) -> int:
        """Memory the running requests will still grow into: their reservation minus what
        their KV already occupies (the live host reading counts the occupied part). A paused row gave its up and asks
        anew before it goes on."""
        gate = self.memory_gate
        total = 0
        for j in running:
            if j.mem_est and not _gave_way(j):
                done = (
                    max(
                        0,
                        j.stats.cached_tokens - getattr(j, "adopted_tokens", 0),
                    )
                    + j.stats.prefill_done
                    + j.stats.generated
                ) * gate.kv_per_token
                total += max(0, j.mem_est - done)
        return total

    def committed_now(self) -> int:
        """Not-yet-materialized bytes of the requests running now: what the ledger tells every other host's
        admission to count as taken (see ``MemoryLedger.register_committed_source``)."""
        if self.memory_gate is None:
            return 0
        # _driver_jobs is mutated on the MLX thread without the runner lock; list() of a dict view is atomic under the GIL
        running = [j for j in list(self._driver_jobs.values()) if not j.terminal]
        return self._committed_bytes(running) + self.handover_bytes()

    # this model's own weights lease in the ledger (runner_build wires the engine's)
    weights_lease: Callable[[], Any] | None = None

    def _asking(self, job: _Job) -> Asking:
        ask = getattr(self, "weights_lease", None)
        lease = ask() if ask else None
        return None if lease is None else lease.owner, getattr(job, "scope", None)

    def _other_bytes(self) -> int:
        """Ledger bytes this model does not own: other models' weights and caches, other work."""
        lease = self.weights_lease() if self.weights_lease else None
        if lease is None:
            return 0
        own = {lease.owner, *self._ledger_owners}
        return sum(r["bytes"] for r in self.ledger.snapshot() if r["owner"] not in own)

    @staticmethod
    def _ticket_held_bytes(job: _Job, gate: Any) -> int:
        """Bytes of the job's own SSD restore ticket that the host reading already counts (its padded arrays are
        allocated before the job is admitted, so billing them again holds a restored turn on its own restore).

        Read at every judgment and never written into ``mem_est``: a ticket that failed, was released, or whose
        arrays a lookup took over (all close it) counts nothing. The ticket was begun from this job's own ids (never
        re-matched here: that walks the whole prefix, per slice, between decode steps). Capped at the prompt's own K/V, so padding can
        never discount the tail, output or workspace; nothing with a shared-prefix discount, which already left
        the restored rows out."""
        ticket = job.__dict__.get("_restore_ticket")
        if (
            ticket is None
            or ticket.state not in ("running", "done")
            # a restored ticket's rows are not new memory once the lookup adopts them: never both discounts
            or job.adopted_tokens
        ):
            return 0
        return cast(
            int, max(0, min(ticket.allocated, len(job.ids) * gate.kv_per_token))
        )

    def _estimate_job(self, job: _Job, gate: Any) -> int:
        """The request's bytes, the first time and after a measurement: without the flush copy a reference checkpoint or a
        skipped store does not make (the adoption is billed on top by ``_bill_adoption``)."""
        need = gate.estimate(len(job.ids), job.max_tokens)
        if getattr(job, "reference_only", False):
            need += self._reference_pad_bytes(job, gate)
            if not job.__dict__.get("_reference_tip_only"):
                need -= gate.flush_bytes(len(job.ids))
        elif getattr(job, "flush_off", False):
            need -= gate.flush_bytes(len(job.ids))
        return cast(int, need)

    def _memory_wait(self, job: _Job, active: list) -> bool:
        """Hold ``job`` in the queue (True) while the host has no headroom for it. The first
        request of an idle runner is always admitted; the reason is reported through
        ``stats.queue_reason`` (x_yunshu, the console queue, the metrics)."""
        gate = self.memory_gate
        if gate is None:
            return False
        try:
            running = [j for j in active if not j.terminal]
            if job.mem_est and job.mem_rev != getattr(gate, "rev", 0):
                # measured since this request was estimated: judge it on the new figures
                job.mem_est = job.adopt_saved = job.adopted_tokens = 0
            job.mem_rev = getattr(gate, "rev", 0)
            if job.mem_est == 0:
                job.mem_est = BatchRunner._estimate_job(self, job, gate)
                if len(job.ids) >= 8192:
                    logger.info(
                        "Memory admission: %d-token prompt (+%d max) estimated %.2f GiB, free under the working set %s",
                        len(job.ids),
                        job.max_tokens,
                        job.mem_est / (1 << 30),
                        "n/a"
                        if gate.hard_free() is None
                        else f"{gate.hard_free() / (1 << 30):.2f} GiB",
                    )
                apc = getattr(self, "apc_manager", None)
                if apc is not None and hasattr(apc, "reserve_context"):
                    # the checkpoint this request leaves must keep room for the conversation's next turn
                    apc.reserve_context = len(job.ids)
            # the adoption first: a job whose tip will be adopted gets no ticket discount on top
            self._bill_adoption(job)
            own = BatchRunner._ticket_held_bytes(job, gate)
            if not self._decode_follows(job) and gate.needs_held_release(
                max(0, job.mem_est - own)
            ):
                # the finished reply's cache is held for a follow-up this request is not: its bytes are known, so release
                # them now and judge the request on the room it really has
                before, state = gate.hard_free(), _mem_state()
                freed = self.release_held_decode()
                after = gate.hard_free()
                logger.info(
                    "Memory admission: released the held reply cache (%.2f GiB) for a %d-token prompt; room %s -> %s (%s -> %s)",
                    freed / (1 << 30),
                    len(job.ids),
                    _gib(before),
                    _gib(after),
                    state,
                    _mem_state(),
                )
                # the release can change what is adoptable: bill again
                self._bill_adoption(job)
                own = BatchRunner._ticket_held_bytes(job, gate)
            committed = BatchRunner._promised_bytes(self, running, job)
            busy = BatchRunner._any_active(self, running, job)
            from .apc_reference import TIP_REFERENCE_MIN_BYTES, wants_reference
            from .round_driver.driver import REFERENCE_HEADROOM_TOKENS

            driver = getattr(self, "driver", None)
            reference = wants_reference(
                len(job.ids) * gate.kv_per_token,
                (len(job.ids) + REFERENCE_HEADROOM_TOKENS) * gate.kv_per_token,
                getattr(getattr(self, "apc_manager", None), "memory_max_bytes", None),
                tip=(
                    getattr(driver, "reference_tip_supported", lambda: False)()
                    and len(job.ids) * getattr(gate, "buffer_kv_per_token", 0)
                    >= TIP_REFERENCE_MIN_BYTES
                ),
            )
            if (
                reference
                and getattr(job, "cache_store", False)
                and not getattr(job, "reference_only", False)
                and gate.flush_per_token
                and getattr(
                    getattr(self, "driver", None), "reference_supported", lambda: False
                )()
            ):
                # The automatic smaller tip is only a candidate: measured bytes per
                # token include the indexer and recurrent state, whereas capture's
                # cutoff counts K/V alone. Keep its flush reservation if the actual
                # capture declines it. The large-reference discount is unchanged.
                job.__dict__["_reference_tip_only"] = len(
                    job.ids
                ) * gate.kv_per_token < float(
                    settings.get("YUNSHU_APC_REFERENCE_MIN_GB")
                ) * (1 << 30)
                job.reference_only = True
                job.mem_est = BatchRunner._estimate_job(self, job, gate) - getattr(
                    job, "adopt_saved", 0
                )
                logger.info(
                    "Memory admission: %d-token prompt admitted at %.2f GiB (%s)",
                    len(job.ids),
                    job.mem_est / (1 << 30),
                    "conversation tip candidate: flush copy still reserved"
                    if job.__dict__["_reference_tip_only"]
                    else "its final checkpoint is a reference: no flush copy",
                )
            if (
                getattr(job, "cache_store", False)
                and gate.flush_per_token
                # A reference_only job's estimate ALREADY excludes the flush copy (its final
                # checkpoint is the row's own buffers, no second copy) — subtracting the flush
                # again would admit it flush-bytes under its real footprint and skip the very
                # reference store the discount assumed. Production 12-20 09:56:56: a 961581-token
                # turn lean-skipped "41.75 -> 5.64 GiB" (41.75 was already post-reference):
                # 36 GiB of under-admission beside a swapping host, and the tip chain broken.
                and not getattr(job, "reference_only", False)
                and self.ledger.would_refuse(
                    max(0, job.mem_est - own), committed, busy, host=gate
                )
            ):
                # The prefix cache is a cache: its end-of-prefill checkpoint flush is the part of the estimate a request can do
                # without. When the prompt fits only without it, serve the request and skip its checkpoint stores (the prefix
                # lookup still runs) instead of refusing it (1M tokens on Qwen4-35B-A3B: 98.8 GiB with the flush, 61 without,
                # 81.8 free).
                lean = job.mem_est - gate.flush_bytes(len(job.ids))
                if lean < job.mem_est and not self.ledger.would_refuse(
                    max(0, lean - own), committed, busy, host=gate
                ):
                    logger.warning(
                        "Memory admission: %d-token prompt admitted without its APC checkpoint flush (estimate %.2f -> %.2f GiB)",
                        len(job.ids),
                        job.mem_est / (1 << 30),
                        lean / (1 << 30),
                    )
                    job.cache_store = False
                    job.flush_off = True
                    job.mem_est = lean
                    engagement.count("apc_store_skipped_memory")
            decision = BatchRunner._judge_job(self, job, gate, own, running)
        except Exception as exc:
            logger.warning(
                "memory gate failed (%s); admitting without it",
                type(exc).__name__,
                exc_info=True,
            )
            fallbacks.record("memory_gate_failed", repr(exc))
            return False
        if (
            not decision.admit
            and (getattr(gate, "unmeasured", False) or getattr(gate, "one_pass", False))
            and getattr(gate, "probe_wanted", None) is not None
        ):
            gate.probe_wanted.set()  # held or refused on an unfinished measurement: the next pass runs now
        if decision.refuse:
            from .memory_admission import (
                MemoryAdmissionError,
                prompt_refusal,
            )

            logger.warning("Memory admission: request refused (%s)", decision.detail)
            if (load := getattr(job, "load", None)) is not None:
                load.short = getattr(decision, "short_bytes", 0)
                load.first = int(job.mem_est * (1 + ESTIMATE_MARGIN))
            if getattr(decision, "busy", False):
                raise MemoryBusyError(decision.detail, self.ledger.RETRY_AFTER_S)
            if getattr(gate, "unmeasured", False) or (
                getattr(gate, "one_pass", False) and getattr(gate, "second_due", False)
            ):
                # a generous bound, or one pass with its margin and the second to come: say "later", never "too long"
                # (the probe is asked above)
                raise MemoryBusyError(
                    f"this model was not measured yet ({decision.detail}); retry in {self.ledger.RETRY_AFTER_S} s",
                    self.ledger.RETRY_AFTER_S,
                )
            if decision.limit_bytes is None:
                raise MemoryAdmissionError(decision.detail)
            raise prompt_refusal(
                gate,
                len(job.ids),
                job.max_tokens,
                # the job's own ticket is released with the refusal: its bytes are room again
                decision.limit_bytes + own,
                self._other_bytes(),
                decision.detail,
                needed_bytes=int(job.mem_est * (1 + ESTIMATE_MARGIN)),
                other_running=BatchRunner._any_active(self, running, job)
                or BatchRunner._promised_bytes(self, running, job) > 0,
            )
        load = getattr(job, "load", None)
        if load is not None:
            load.first = int(job.mem_est * (1 + ESTIMATE_MARGIN))
        if decision.admit:
            if load is not None:
                load.says(None)
            job.idle_held_at = 0.0
            if job.mem_held_at:
                job.stats.extra["memory_wait_ms"] = round(
                    (time.perf_counter() - job.mem_held_at) * 1000, 1
                )
            job.stats.queue_reason = None
            job.stats.queue_detail = None
            self.ledger.go_for(
                gate,
                max(0, job.mem_est - own),
                lambda: not job.terminal,
                committed=committed,
                background=POLICY.is_background(job.priority),
            )
            return False
        if not job.mem_held_at:
            job.mem_held_at = time.perf_counter()
            gate.holds += 1
            logger.warning(
                "Memory admission: request held in queue (%s)", decision.detail
            )
            # SPEC-67 Stage A: one advisory line per held long turn — where the prompt's longest
            # boundary lives (RAM / in-flight write-behind / SSD), the bytes each holds, and why
            # the RAM tier gave the billing no discount. Namespace-blind: the driver derives the
            # row's salt at row creation (apc_salt folds drafting/ngram + its arithmetic id), so
            # admission cannot resolve it — the token prefix is the conversation's identity. Its
            # own try: the hold branch sits outside the gate's admit-without-it fallback, so a
            # diagnostic failure must never escape to _memory_wait's caller.
            try:
                apc_diag = getattr(
                    getattr(self, "apc_manager", None), "admission_diagnostic", None
                )
                if apc_diag is not None:
                    apc_diag(
                        _keys(job),
                        mem_est=job.mem_est,
                        detail=decision.detail,
                    )
            except Exception:
                engagement.count("apc_admission_diagnostic_failed")
                logger.debug("admission diagnostic failed", exc_info=True)
        held_s = time.perf_counter() - job.mem_held_at
        longest = HELD_MAX_S
        if load is not None:
            # nobody else can load meanwhile: no longer than a load waits for its room
            longest = self.ledger.HOLD_MAX_S
            load.says(f"its test request waits for memory ({decision.detail})")
        self.ledger.want_idle_models(
            decision,
            lambda: not job.terminal and job.stats.queue_reason is not None,
            gate=gate,
            background=POLICY.is_background(job.priority) or load is not None,
            held_s=held_s,
            asking=BatchRunner._asking(self, job),
        )
        if held_s >= longest and not (
            not POLICY.is_background(job.priority)
            and getattr(self, "yield_background", bool)()
        ):
            # bounded: the client is told to retry rather than waiting for good
            raise MemoryBusyError(
                f"waited {held_s:.0f} s for memory held by running requests ({decision.detail}); "
                f"retry in {self.ledger.RETRY_AFTER_S} s",
                self.ledger.RETRY_AFTER_S,
            )
        job.stats.queue_reason = decision.reason
        job.stats.queue_detail = decision.detail
        return True

    def _fits_beside(self, job: _Job, blocker: _Job, running: list) -> bool:
        """Whether admitting ``job`` cannot delay ``blocker``: both fit what is free once the rows running now have ended."""
        gate = getattr(self, "memory_gate", None)
        if gate is None or (room := gate.available()) is None:
            return False
        mine = job.mem_est or gate.estimate(len(job.ids), job.max_tokens)
        need = int((blocker.mem_est + mine) * (1 + ESTIMATE_MARGIN))
        # they give back what they hold now; what they have not allocated yet is still part of the room
        given_back = sum(j.mem_est for j in running) - self._committed_bytes(running)
        return bool(need <= room + given_back - gate.reserve)

    @staticmethod
    def _load_of(job: _Job) -> dict[str, Any]:
        """The load ``job`` is a part of (its test request), which it does not wait for."""
        load = getattr(job, "load", None)
        return {} if load is None else {"load": load}

    def _promised_bytes(self, running: list, job: _Job) -> int:
        """What is admitted but not yet allocated: our rows, and every other host of this process."""
        other = getattr(self.ledger, "committed_bytes", None)
        mine = self.__dict__.get("_committed_owner")
        return self._committed_bytes(running) + (
            other(exclude=mine, **BatchRunner._load_of(job)) if other else 0
        )

    def yield_background(self) -> bool:
        """True while background rows of any runner still hold memory: they give it up one at a time
        (``_yield_background``), so until then an interactive request is neither refused nor ended."""
        return PRESENCE.background_holds_memory()

    def _any_active(self, running: list, job: _Job) -> bool:
        """Whether anything of this process is working besides this admission."""
        working = getattr(self.ledger, "working", None)
        mine = self.__dict__.get("_committed_owner")
        return bool(running) or bool(
            working and working(exclude=mine, **BatchRunner._load_of(job))
        )

    def _judge_job(self, job: _Job, gate: Any, own: int, running: list) -> Any:
        """The ledger's verdict. With nothing running, a shortfall first releases our own idle caches (the finished reply
        this request does not continue, then prefix-cache RAM entries) and judges again; what is still short is another
        program's, and the bounded wait is counted from the first such hold."""

        follows = self._decode_follows(job)

        def judge() -> Any:
            busy = BatchRunner._any_active(self, running, job)
            estimate = max(0, job.mem_est - own)
            if not busy and follows:
                # it continues the held reply: that cache is in memory already and is what the request will use
                held = getattr(gate, "held_bytes", lambda: 0)()
                estimate = max(
                    0, estimate - min(held, len(job.ids) * gate.kv_per_token)
                )
            since = getattr(job, "idle_held_at", 0.0)
            waited = time.perf_counter() - since if since and not busy else 0.0
            return self.ledger.judge(
                estimate,
                BatchRunner._promised_bytes(self, running, job),
                busy,
                host=gate,
                repeat=bool(job.mem_held_at),
                waited_s=waited,
                person=not POLICY.is_background(job.priority)
                and getattr(job, "load", None) is None,
                asking=BatchRunner._asking(self, job),
            )

        decision = judge()
        short = getattr(decision, "short_bytes", 0)
        ours = getattr(decision, "idle", False) and not getattr(
            decision, "models", False
        )
        if short and ours and not job.__dict__.get("_idle_released"):
            # once per wait: looking again every few ms must not empty the prefix cache entry by entry
            job.__dict__["_idle_released"] = True
            freed = 0
            if not follows and gate.held_bytes():
                freed += self.release_held_decode()
            shed = getattr(getattr(self, "apc_manager", None), "shed_ram", None)
            if shed is not None and freed < short:
                freed += int(shed(short - freed))
            if freed:
                logger.info(
                    "Memory admission: released %.2f GiB of idle caches for a %d-token prompt",
                    freed / (1 << 30),
                    len(job.ids),
                )
                gate.forget()
                # the shed may have taken the tip that was to be adopted: bill again
                self._bill_adoption(job)
                own = BatchRunner._ticket_held_bytes(job, gate)
                decision = judge()
        if not getattr(decision, "idle", False):
            job.idle_held_at = 0.0
            job.__dict__.pop("_idle_released", None)
        elif not getattr(job, "idle_held_at", 0.0):
            job.idle_held_at = time.perf_counter()
        return decision

    def _chunk_refusal(self, row: Any, tokens: int) -> Any:
        """Why ``row``'s next prefill chunk must not run (None: run it). Admission is a prediction and the host can
        shrink: the chunk's workspace (the K/V was reserved at the first span) has to fit what is free now, own caches
        given back first; critical pressure counts on the second reading in a row. ``CHUNK_WAIT``: evicted checkpoints are
        still with the SSD writer; ask again next step, for ``CHUNK_WAIT_S`` at most."""
        gate = self.memory_gate
        if gate is None:
            return None
        host = gate.host()
        twice = False
        if host is None or host.level < LEVEL_CRITICAL:
            self.__dict__.pop("_critical_at", None)
        else:
            # two readings, not two calls: a reading is cached and every row asks
            first = self.__dict__.setdefault("_critical_at", gate.read_at)
            twice = gate.read_at != first
        need = int(
            gate.chunk_workspace(tokens, len(row.req.ids)) * (1 + ESTIMATE_MARGIN)
        )

        def short() -> bool:
            room = gate.available()
            return room is not None and need > room

        # critical pressure gives caches back; only a chunk that does not fit ends a row
        if not short() and not twice:
            row.memory_wait_until = 0.0
            return None
        freed = self.release_held_decode() if gate.held_bytes() else 0
        manager = getattr(self, "apc_manager", None)
        shed = getattr(manager, "shed_ram", None)
        coming = getattr(manager, "coming_bytes", lambda: 0)
        until = getattr(row, "memory_wait_until", 0.0)
        # what is already with the writer is not asked for again; a row that is waiting has asked
        if shed is not None and not until and need > coming():
            freed += int(shed(need - coming()))
        if freed:
            gate.forget()
        if coming():
            mx.clear_cache()
            gate.forget()
            now = time.monotonic()
            if short() and (not until or now < until):
                row.memory_wait_until = until or now + CHUNK_WAIT_S
                return CHUNK_WAIT
        # what was on its way did not come (too slow, or a running row holds it): what is still idle goes before a refusal
        handed = short() and shed is not None and bool(shed(need))
        if handed:
            mx.clear_cache()
            gate.forget()
        if short() and coming():
            # bytes are on their way: inside the deadline it goes on waiting; a shed made at the deadline gets one more
            now = time.monotonic()
            if not until or now < until:
                row.memory_wait_until = until or now + CHUNK_WAIT_S
                return CHUNK_WAIT
            if handed and not getattr(row, "memory_wait_extended", False):
                row.memory_wait_extended = True
                row.memory_wait_until = now + CHUNK_WAIT_S
                return CHUNK_WAIT
        row.memory_wait_until = 0.0
        if not short():
            row.memory_wait_extended = False
            return None
        if self.yield_background() and not POLICY.is_background(
            row.req.handle.priority
        ):
            # background rows give theirs up (``_yield_background``, one at a time); until then this row waits
            self._chunk_short = True
            # held, like a row that waits for the writer (younger prompts must not take the room). The time only runs
            # out once no background row is left: it is set anew at every question until then
            row.memory_wait_until = time.monotonic() + CHUNK_WAIT_S
            return CHUNK_WAIT
        if self._models_go_for(row, need - (gate.available() or 0)):
            row.memory_wait_until = time.monotonic() + CHUNK_WAIT_S
            return CHUNK_WAIT
        detail = (
            f"memory ran short after {row.done} of {len(row.req.ids)} prompt tokens "
            f"(the next part needs {need / (1 << 30):.2f} GiB)"
        )
        logger.warning("Memory: ending one request, the others continue: %s", detail)
        engagement.count("prefill_chunk_refused")
        # admission accepted this prompt, so what is missing was taken since (another model, another program): busy,
        # never "too long", which makes an agent compact for good
        return MemoryBusyError(detail, self.ledger.RETRY_AFTER_S)

    def _models_go_for(self, row: Any, short: int) -> bool:
        """A person's row lacks ``short`` bytes for its next chunk, and unloading models nobody uses gives them: ask for it.
        True while that is worth waiting for, ``HOLD_MAX_S`` at most."""
        now = time.monotonic()
        asked = getattr(row, "models_asked_at", 0.0) or now
        if (
            (job := getattr(row.req, "handle", None)) is None
            or now - asked >= self.ledger.HOLD_MAX_S
            or POLICY.is_background(job.priority)
            or self.ledger.other_models(self._asking(job))[0] < short
        ):
            return False
        row.models_asked_at = asked
        self.ledger.unload_idle_models(lambda: 0 if job.terminal else short, short)
        return True

    def _judge_last_shed(self, now: float) -> None:
        """Once, at the first tick after the last shed when nothing of it is still with the SSD writer: did memory come
        back? If none did (a running request owns those buffers), the pressure path leaves the cache alone for a while.
        A shed older than the writer's age limit is not judged: other things have moved the reading by then."""
        from .apc_manager import COMING_MAX_S

        check = getattr(self, "_shed_check", None)
        if check is None:
            return
        shed_bytes, active, at = check
        if now - at > COMING_MAX_S:
            self._shed_check = None
            return
        if getattr(self.apc_manager, "coming_bytes", lambda: 0)():
            return
        self._shed_check = None
        if active - mx.get_active_memory() < shed_bytes // 10:
            self._shed_stalled_until = now + SHED_STALL_S
            engagement.count("apc_shed_freed_nothing")

    def _shed_under_pressure(self) -> None:
        """Host memory is short: give encoded image features back (cheap to make again), then APC RAM entries (to SSD
        where configured), before the kernel starts swapping."""
        gate = self.memory_gate
        shed = getattr(self.apc_manager, "shed_ram", None)
        store = self.feature_store
        now = time.monotonic()
        if gate is None or (shed is None and store is None):
            return
        if now - self._last_shed < 1.0:
            return
        self._last_shed = now
        # Track the disk state: the APC RAM budget is sized once at load, so a volume that
        # frees afterwards leaves a stale no-SSD tier (and a tier//2 handoff bound). Re-probe
        # here, at most once a second; best-effort -- never fails the decode step over it.
        recheck = getattr(self, "_apc_budget_recheck", None)
        if recheck is not None:
            try:
                recheck()
            except Exception as exc:
                engagement.count("apc_budget_recheck_failed")
                logger.warning("APC budget recheck failed (%s)", type(exc).__name__)
        self._judge_last_shed(now)
        want = gate.pressure_shortfall()
        if want <= 0:
            return
        if self._reply_kept():  # before any entry of the prefix cache
            want -= self.release_held_decode()
            if want <= 0:
                return
        if now < getattr(self, "_shed_stalled_until", 0.0):
            host = getattr(gate, "host", lambda: None)()
            if host is None or host.level < LEVEL_CRITICAL:
                return
        if store is not None:
            want -= store.reclaim(want)
        # what the writer still holds from the last shed is coming: ask only for the rest
        want -= getattr(self.apc_manager, "coming_bytes", lambda: 0)()
        if want <= 0 or shed is None:
            return
        active = (
            mx.get_active_memory()
        )  # before: files already on disk free inside the call
        freed = int(shed(want))
        if freed:
            self._shed_check = (freed, active, now)
            gate.sheds += 1
            gate.shed_bytes += freed
            logger.warning(
                "Memory pressure: shed %.2f GiB of APC RAM entries (short by %.2f GiB)",
                freed / (1 << 30),
                want / (1 << 30),
            )

    #: how often a waiting request refreshes the file time of the SSD checkpoint it will restore
    KEEP_RESTORE_S = 30.0

    def _keep_restore_source(self, job: _Job) -> None:
        """Make the SSD files this request will restore the most recently used: while it waits for memory
        (minutes) nothing else marks them as needed, and they are by definition old. Never fails the admission."""
        manager = getattr(self, "apc_manager", None)
        driver = getattr(self, "driver", None)
        now = time.monotonic()
        if (
            manager is None
            or driver is None
            or now - job.__dict__.get("_kept_at", -self.KEEP_RESTORE_S)
            < self.KEEP_RESTORE_S
        ):
            return
        job.__dict__["_kept_at"] = now
        try:
            extra = int(self._driver_extra_hash(job))
            for n in (False, True) if job.ngram else (False,):
                for d in (True, False):
                    files = manager.disk_hit_files(
                        job.ids, driver.apc_salt(extra, d, n)
                    )
                    if files:
                        for f in files:
                            os.utime(f, None)
                        return
        except Exception as exc:
            fallbacks.record("apc_restore_touch_failed", repr(exc))
            logger.debug("APC: could not refresh a waiting restore (%r)", exc)

    def _idle_pressure_check(self) -> None:
        """On the watch thread: hand a shed to the MLX thread when the runner is idle and the host is short (R2-MEMORY M14:
        a conversation ends, a heavy app opens, and the RAM tier stayed although it was already on the SSD)."""
        gate = self.memory_gate
        if gate is None or self.apc_manager is None or self._executor is None:
            return
        with self._lock:
            busy = self._has_work()
        if busy or gate.pressure_shortfall() <= 0:
            self._idle_shed = None  # a running slice loop sheds by itself
            return
        # the host's warning level asks for memory whatever is available: stop once shedding does not help
        host = gate.host()
        available = host.room(squeeze=True) if host is not None else 0
        futile = 0
        if (last := self.__dict__.get("_idle_shed")) is not None:
            was, shed_before, futile = last
            shed = gate.shed_bytes - shed_before
            if shed > 0:
                futile = 0 if available - was >= shed // 2 else futile + 1
                last = (available, gate.shed_bytes, futile)
        if futile >= 2:
            self._idle_shed = last
            return
        self._idle_shed = (available, gate.shed_bytes, futile)
        self._executor.submit(self._shed_under_pressure)

    def _own_salt(self, job: _Job, driver: Any) -> int:
        """The namespace ``job``'s row will look up in, as ``RoundDriver.add`` works it out: it follows whether the row
        drafts (and by n-gram), and a guide that runs as a logits processor keeps it from doing either."""
        processors = [
            p for p in (job.processors or []) if not isinstance(p, Fp32LogitsProcessor)
        ]
        guide = job.guide if job.guide is not None and self._driver_guide(job) else None
        blocked = job.guide is not None and guide is None
        drafting = not blocked and driver.will_draft(
            sampling=job.sampling,
            processors=processors,
            logprobs=job.logprobs,
            draft=job.allow_draft,
        )
        ngram = not blocked and driver.ngram_ok(
            SimpleNamespace(
                ngram=job.ngram,
                sampling=job.sampling,
                guide=guide,
                budget=job.budget,
                prompt_logprobs=job.prompt_logprobs,
                processors=processors,
            )
        )
        return int(
            driver.apc_salt(
                int(self._driver_extra_hash(job)), bool(drafting), bool(ngram)
            )
        )

    def _reply_reaches(self, job: _Job, salt_of_job: int) -> int:
        """Rows of the held or standing reply of ``job``'s conversation that its prompt begins with, all of them
        (0: none, another salt or adapter, a prompt that left the reply part way, or a background request)."""
        if POLICY.is_background(job.priority):
            return 0  # the slot is a person's (B-541)
        ids = _keys(job)
        if self._decode_follows(job):
            group, prev, caches = self._decode_pending[:3]
            held = {n for n in (_held_rows(c) for c in caches) if n is not None}
            reply = getattr(group, "reply_tokens", None)
            if reply is None:
                reply = list(_keys(prev)) + list(prev.generated)
            salt = getattr(group, "driver_salt", None)
            salt = int(prev.apc_salt or 0) if salt is None else int(salt)
            if len(held) == 1 and salt == salt_of_job:
                n = held.pop()
                if (
                    n <= len(reply)
                    and n < len(ids)
                    and list(ids[:n]) == list(reply[:n])
                ):
                    return n
        standing = getattr(self.apc_manager, "_standing", None)
        if standing is not None:
            tokens, _rows, salt = standing
            n = len(tokens)
            if salt == salt_of_job and n < len(ids) and tuple(ids[:n]) == tokens:
                return n
        return 0

    def _reply_covers_disk(self, job: _Job) -> bool:
        """The reply reaches as far as the SSD checkpoint a lookup of this prompt would read, or farther: nothing is
        read ahead or restored for it. Should the reply be gone by the time of the lookup (memory pressure, a newer
        reply), the lookup restores from the SSD itself, as without these two steps.

        Asked before every slice the job waits for, and matching a long prompt costs milliseconds: the answer is kept
        on the job until the held or standing reply changes."""
        manager = getattr(self, "apc_manager", None)
        if manager is None:
            return False
        standing = getattr(manager, "_standing", None)
        held = (
            self.__dict__.get("_decode_token"),
            self.__dict__.get("_decode_pending") is not None,
            None if standing is None else standing[0],
        )
        kept = job.__dict__.get("_reply_covers")
        if kept is not None and all(a is b for a, b in zip(kept[0], held, strict=True)):
            return bool(kept[1])
        answer = self._ask_reply_covers_disk(job)
        job.__dict__["_reply_covers"] = (held, answer)
        return answer

    def _ask_reply_covers_disk(self, job: _Job) -> bool:
        try:
            find = getattr(self.apc_manager, "_disk_hit", None)
            driver = job.driver or self.driver
            if find is None or driver is None:
                return False
            salt = self._own_salt(job, driver)
            reach = self._reply_reaches(job, salt)
            if not reach:
                return False
            hit = find(_keys(job), salt)
            return hit is None or hit[0][1] <= reach
        except Exception as exc:  # an optimisation only: the checkpoint is read
            fallbacks.record("apc_reply_reach_failed", repr(exc))
            return False

    def _ssd_wait(self, job: _Job, running: list[_Job]) -> bool:
        """Hold ``job`` while its SSD checkpoint is read ahead or restored in steps; nothing is, where the reply of
        its own conversation reaches as far."""
        if "_restore_ticket" in job.__dict__:
            return self._restore_wait(job, running)
        if self._reply_covers_disk(job):
            engagement.count("apc_restore_not_needed_reply_held")
            return False
        return self._disk_prefetch_wait(job, running) or self._restore_wait(
            job, running
        )

    def _disk_prefetch_wait(self, job: _Job, running: list[_Job]) -> bool:
        """Hold only while measured remaining I/O beats prefill of the extra cached tokens.

        Refusal is request-scoped: restore tickets and the later lookup must both avoid SSD,
        while other requests (including those whose prefixes are in RAM) remain admissible.
        """
        from .settings import get as _get

        manager = self.apc_manager
        driver = self.driver
        if (
            manager is None
            or driver is None
            or not _get("YUNSHU_APC_DISK_PREFETCH")
            or (job.cache_plan is not None and job.cache_plan.get("writes") == [])
        ):
            return False
        try:
            extra = int(self._driver_extra_hash(job))
            # job.ngram is a bool (the driver's row.ngram exists only when it is set): ``is not None`` always named the
            # ":ngram" namespace, so no salt matched the checkpoint and the hold never engaged (S32d, 12-15)
            salts = [
                driver.apc_salt(extra, d, n)
                for n in ((False, True) if job.ngram else (False,))
                for d in (True, False)
            ]
            ready = manager.prefetch_ready(
                _keys(job), salts, memo=job.__dict__.setdefault("_prefetch_memo", {})
            )
            if "_prefetch_logged" not in job.__dict__:
                job.__dict__["_prefetch_logged"] = True
                logger.info(
                    "APC prefetch check: %d prompt tokens, %d row(s) running, ready=%s",
                    len(job.ids),
                    len(running),
                    ready,
                )
            if job.__dict__.get("_prefetch_memo", {}).get("bypass"):
                job.__dict__["_prefetch_bypass"] = True
            return not ready
        except Exception as exc:
            logger.warning(
                "APC prefetch check failed (%s); admitting",
                type(exc).__name__,
                exc_info=True,
            )
            fallbacks.record("apc_prefetch_check_failed", repr(exc))
            job.__dict__["_prefetch_bypass"] = True
            return False

    def _restore_wait(self, job: _Job, running: list[_Job]) -> bool:
        """Hold ``job`` while the padded arrays of its big SSD checkpoint are built one chunk per round (``apc_restore``).

        Beside running rows AND on an empty batch alike (SPEC-65c Q1): a lone request's restore used to run as one
        full-speed block, and production 12-20 showed that block (4-14 s, one cold chunk eval up to 2780 ms) is what
        the stall reporter caught -- every arrival inside the window waited behind the busy executor. Stepped, the
        job costs the thread one bounded unit (~13-23 ms) per slice and the arrivals interleave; the slice loop stays
        alive through the held job (it sits in ``_pending``). The ticket is begun once per job; ``_step_restore``
        gives the oldest one a unit each slice. A ticket that ended (done, failed) admits the job: done, the lookup
        inside ``driver.add`` takes the finished arrays over; failed, it restores or goes cold on its own, exactly as
        without tickets. Any failure here admits."""
        if job.__dict__.get("_prefetch_bypass"):
            return False
        ticket = job.__dict__.get("_restore_ticket")
        if ticket is not None:
            return not ticket.ended
        manager = getattr(self, "apc_manager", None)
        driver = getattr(self, "driver", None)
        if (
            "_restore_tried" in job.__dict__
            or manager is None
            or driver is None
            or (job.cache_plan is not None and job.cache_plan.get("writes") == [])
            or not hasattr(manager, "restore_begin")
        ):
            return False
        job.__dict__["_restore_tried"] = True
        try:
            extra = int(self._driver_extra_hash(job))
            salts = [
                driver.apc_salt(extra, d, n)
                for n in ((False, True) if job.ngram else (False,))
                for d in (True, False)
            ]
            ticket = manager.restore_begin(_keys(job), salts)
        except Exception as exc:
            logger.warning(
                "APC restore begin failed (%s); admitting",
                type(exc).__name__,
                exc_info=True,
            )
            fallbacks.record("apc_restore_begin_failed", repr(exc))
            return False
        if ticket is None:
            return False
        job.__dict__["_restore_ticket"] = ticket
        tickets = self.__dict__.setdefault("_restore_tickets", [])
        if ticket not in tickets:
            tickets.append(ticket)
        if not running:
            # the empty-batch engagement proof (SPEC-65c Q1): the ticket now steps where the
            # plain whole-loop restore used to run
            engagement.count("apc_restore_ticket_lone")
        logger.info(
            "APC restore ticket: %d-token checkpoint, %d row(s) running, restoring one chunk per round",
            ticket.n,
            len(running),
        )
        return True

    def _restore_release(self, job: _Job) -> None:
        memo = job.__dict__.get("_prefetch_memo")
        manager = getattr(self, "apc_manager", None)
        prefetcher = getattr(manager, "_prefetcher", None)
        if memo is not None and prefetcher is not None:
            prefetcher.release(memo)
        self._restore_pause(job)

    def _restore_pause(self, job: _Job) -> None:
        """Give back restore arrays while queued; retain the off-thread read's lease."""
        ticket = job.__dict__.pop("_restore_ticket", None)
        if ticket is not None:
            ticket.release()

    def _step_restore(self, interactive: bool = False) -> None:
        """At most one restore unit per slice, for the oldest running ticket: the share one prefill chunk of another row takes
        in the same slice. Cancelled and finished jobs release their tickets first. ``interactive``: background
        requests' tickets pause like their rows."""
        tickets = self.__dict__.get("_restore_tickets")
        if not tickets:
            return
        for ticket in list(tickets):
            if ticket.ended:
                tickets.remove(ticket)
        paused = set()
        if interactive:
            # two requests for one checkpoint share the ticket: an interactive holder keeps it going
            tickets_of = [
                (
                    id(j.__dict__.get("_restore_ticket")),
                    POLICY.is_background(j.priority),
                )
                for j in self._pending
            ]
            paused = {t for t, bg in tickets_of if bg} - {
                t for t, bg in tickets_of if not bg
            }
        for ticket in tickets:
            if id(ticket) in paused:
                continue
            ticket.step()
            if ticket.ended and getattr(self, "memory_gate", None) is not None:
                # its arrays are all allocated (or gone): the next judgment must not use an older reading
                self.memory_gate.forget()
            break

    def _prefix_wait(self, job: _Job) -> bool:
        """Hold ``job`` while another row prefills a checkpoint that ``job``'s own lookup will restore.

        The APC manager exists only for models whose cache components snapshot and restore exactly
        (``apc_manager.prefix_cache_refusal``), so the restore a waiter gets is the one every second turn
        gets; split-invariant prefill is not required.

        A request waits once: for one checkpoint, for as long as its producer moves forward. It moves to another
        producer only when the one it stands behind ends without publishing. Releasing always returns through the normal
        content/media/kernel-validated APC lookup; no KV or sampling state is shared here.
        """
        if (
            not self.singleflight
            or self.apc_manager is None
            or job.__dict__.get("_wait_over")
            or not self._will_look_up(job)
        ):
            return False
        now = time.monotonic()
        current = job.__dict__.get("_wait")
        if current is not None:
            producer, n, seen, moved = current
            done = (producer.stats.prefill_done, bool(producer.stats.t_first))
            if done != seen:
                job.__dict__["_wait"] = (producer, n, done, now)
            elif now - moved >= self.PREFIX_WAIT_STALL_S:
                engagement.count("apc_prefix_wait_stalled")
                return self._wait_done(job)
            if not self._producer_dead(producer):
                if producer.stats.t_first:
                    # an ordinary checkpoint is out by now (the lookup flushes them); a reference one at the join
                    if self._late(producer, n) == "join":
                        return True
                    return self._wait_done(job)
                if self._late(producer, n) == "end":  # published when the reply ends
                    return self._wait_done(job)
                return True
            if self._published(job, producer, n):
                return self._wait_done(job)
        for producer, points in self._prefix_producers:
            n = self._wait_point(job, producer, points)
            if n is None:
                continue
            if self._published(job, producer, n):
                return self._wait_done(job) if current is not None else False
            if current is None:
                job.stats.extra["prefix_wait_tokens"] = n
                engagement.count("apc_prefix_wait")
                logger.info(
                    "APC single-flight wait: prefix=%d producer=%s waiter=%s",
                    n,
                    id(producer),
                    id(job),
                )
            done = (producer.stats.prefill_done, bool(producer.stats.t_first))
            job.__dict__["_wait"] = (producer, n, done, now)
            return True
        return self._wait_done(job) if current is not None else False

    #: a waiter gives up when its producer has not moved for this long (a healthy one steps several times a second;
    #: what is left to prefill only shrinks, so a wait that paid when it began still pays while it moves)
    PREFIX_WAIT_STALL_S = (
        15.0  # a leader held for memory itself may stand still for about 10 s
    )

    def _wait_done(self, job: _Job) -> bool:
        job.__dict__.pop("_wait", None)
        job.__dict__["_wait_over"] = True
        return False

    @staticmethod
    def _will_look_up(job: _Job) -> bool:
        """Whether admitting ``job`` reads the prefix cache at all (``_admit`` and the driver's ``_restore``)."""
        tap = job.speech_tap
        return not (
            job.prompt_logprobs is not None
            or (job.cache_plan is not None and job.cache_plan.get("writes") == [])
            or (tap is not None and tap.needs_full_prefill)
        )

    @staticmethod
    def _producer_dead(producer: _Job) -> bool:
        cancel = producer.cancel_event
        return bool(
            producer.terminal
            or producer.abandoned
            or (cancel is not None and cancel.is_set())
        )

    @staticmethod
    def _remaining(producer: _Job) -> int:
        return (
            len(producer.ids)
            - producer.stats.cached_tokens
            - producer.stats.prefill_done
        )

    def _late(self, producer: _Job, n: int) -> str | None:
        """``"join"`` / ``"end"`` when the checkpoint at ``n`` of ``producer`` is published later than its first
        token (a reference checkpoint), else None. After the first token only one already taken counts."""
        driver = producer.driver or getattr(self, "driver", None)
        ask = getattr(
            driver,
            "reference_pending" if producer.stats.t_first else "late_publication",
            None,
        )
        return None if ask is None else ask(producer, n)

    def _wait_point(self, job: _Job, producer: _Job, points: list[int]) -> int | None:
        """The checkpoint of ``producer`` worth waiting for, or None."""
        if (
            self._producer_dead(producer)
            or producer.salt != job.salt
            # a waiter never stands behind work of a lower class: background prefill is paced and preempted
            # while this interactive request is in the queue
            or (
                POLICY.is_background(producer.priority)
                and not POLICY.is_background(job.priority)
            )
            or (producer.cache_plan is None) != (job.cache_plan is None)
        ):
            return None
        eligible = [
            n for n in points if n < len(job.ids) and n > producer.stats.cached_tokens
        ]
        if job.cache_plan is not None:
            requested = set(
                job.cache_plan.get(
                    "lookup_points", [n for n, _ in job.cache_plan["points"]]
                )
            )
            eligible = [n for n in eligible if n in requested]
        if not eligible:
            return None
        # the two prompts are immutable: their common prefix is measured once per pair, not sliced per point per slice
        memo = job.__dict__.setdefault("_prefix_lcp", {})
        hit = memo.get(id(producer))
        if hit is None or hit[0] is not producer:
            hit = memo[id(producer)] = (
                producer,
                token_prefix.common_prefix_len(_keys(job), _keys(producer)),
            )
        shared = hit[1]
        # what this request can restore without waiting: what the leader itself restored, as far as they agree
        have = min(producer.stats.cached_tokens, shared)
        for n in reversed(eligible):
            if n > shared:
                continue
            # Prefilling the missing ``n - have`` here delays the producer by as much, so waiting is the cheaper
            # of the two only while the producer's remaining prefill is within twice that.
            if self._remaining(producer) > self.PREFIX_WAIT_COST * (n - have):
                return None
            # Demand uses an existing canonical position and matching
            # earlier split plan, never invents a recurrent checkpoint.
            if producer.cache_plan is not None and job.cache_plan is not None:

                def prior(plan, upto=n):
                    return tuple(p for p, _ in plan["points"] if p <= upto)

                if prior(producer.cache_plan) != prior(job.cache_plan):
                    continue
            if not self._reads_checkpoints_of(job, producer):
                return None
            late = self._late(producer, n)
            if late == "end" or (producer.stats.t_first and late != "join"):
                continue
            return n
        return None

    def _published(self, job: _Job, producer: _Job, n: int) -> bool:
        """The publication receipt, asked once per producer and point: it hashes the whole prefix, and before the
        producer ends or hands out its first token its own work does not change the answer."""
        ready = getattr(self.apc_manager, "checkpoint_ready", None)
        if ready is None:
            return False
        asked = job.__dict__.setdefault("_published_asked", {})
        key = (id(producer), n, self._producer_dead(producer))
        if key not in asked:
            asked[key] = bool(ready(_keys(producer)[:n], producer.apc_salt))
        return bool(asked[key])

    def _reads_checkpoints_of(self, job: _Job, producer: _Job) -> bool:
        """Whether ``job``'s lookup will use the cache namespace ``producer`` publishes into. The namespace follows
        the adapter and whether the row drafts (and by n-gram), so a follower that differs would wait and then miss."""
        if job.adapter != producer.adapter or job.cache_salt != producer.cache_salt:
            return False
        driver = job.driver or getattr(self, "driver", None)
        if driver is None or producer.apc_salt is None:
            return True
        memo = job.__dict__
        if "_wait_salt" not in memo:
            processors = [
                p
                for p in (job.processors or [])
                if not isinstance(p, Fp32LogitsProcessor)
            ]
            drafting = driver.will_draft(
                sampling=job.sampling,
                processors=processors,
                logprobs=job.logprobs,
                draft=job.allow_draft,
            )
            memo["_wait_salt"] = driver.apc_salt(
                int(self._driver_extra_hash(job)), drafting, bool(job.ngram)
            )
        return bool(memo["_wait_salt"] == producer.apc_salt)

    def _track_prefix_producer(self, job: _Job):
        if not job.stats.used_apc or not job.cache_store:
            return  # stores nothing: no producer to wait for
        if id(job) in self._driver_jobs:
            # The driver owns its APC: its planned checkpoints (stored by its prefill steps and
            # published after the first token) are what a same-prefix waiter waits for.
            planned = (job.driver or self.driver).planned_checkpoints(job)
            if planned is not None and planned[1]:
                job.apc_salt = planned[0]
                self._prefix_producers.append((job, planned[1]))

    # ── request classes ─────────────────────────────────────────────────
    def interactive_work(self) -> bool:
        """Any interactive request queued or running here (``PRESENCE`` asks every runner)."""
        return self.duplex_ready() or any(
            not POLICY.is_background(j.priority)
            for j in [*self._pending, *list(self._driver_jobs.values())]
        )

    def memory_wanted(self) -> bool:
        """An interactive request here is held for memory, or a running one's next prefill chunk does not fit
        (``PRESENCE`` asks every runner)."""
        if self.__dict__.get("_chunk_short") and any(
            not POLICY.is_background(j.priority)
            for j in list(self._driver_jobs.values())
        ):
            return True
        return any(
            not POLICY.is_background(j.priority) and j.stats.queue_reason == "memory"
            for j in list(self._pending)
        )

    def holds_background(self) -> bool:
        """A background request holds memory here (``PRESENCE`` asks every runner): a row that is not paused, or a restore."""
        return any(
            POLICY.is_background(j.priority) and not _gave_way(j)
            for j in list(self._driver_jobs.values())
        ) or any(
            POLICY.is_background(j.priority) and "_restore_ticket" in j.__dict__
            for j in list(self._pending)
        )

    def background_bytes(self) -> int:
        """What the background rows hold now (array sizes only)."""
        driver = self._background_driver
        if driver is None or not self.holds_background():
            return 0
        held = driver.live_kv_bytes()
        return held[0] if held is not None else 0

    def end_background(self) -> None:
        """End every background request here at the next slice: the user's request needs this model's place, and paused
        rows would keep it for as long as that request waits."""
        self._ending_background = True
        self._wake()

    def _end_background(self) -> None:
        self._ending_background = False
        with self._lock:
            jobs = [j for j in self._pending if POLICY.is_background(j.priority)]
            self._pending = [
                j for j in self._pending if not POLICY.is_background(j.priority)
            ]
        for job in jobs:
            self._restore_release(job)
        for job in list(self._driver_jobs.values()):
            if POLICY.is_background(job.priority):
                self._remove_background_row(job)
                jobs.append(job)
        for job in jobs:
            engagement.count("background_request_ended_for_model")
            # not the yielded error: the engine would start the reply again and keep the model
            self._emit(
                job,
                MemoryBusyError(
                    "this background request was stopped because an interactive request needs the place of its model",
                    BACKGROUND_RETRY_S,
                ),
            )

    def _remove_background_row(self, job: _Job) -> None:
        del self._driver_jobs[id(job)]
        with background_row():
            (job.driver or self.driver).remove(job)

    def _yield_background(self) -> None:
        """An interactive request somewhere in the process is held for memory: give it what background requests hold
        here, their restores first, then the newest row, one at a time (the held request is judged again before the next).
        A row that has produced nothing goes back to the queue and starts again from its last stored checkpoint; one
        whose client may have tokens is paused and goes on from them later (``Recovery.give_way``)."""
        for job in list(self._pending):
            if POLICY.is_background(job.priority) and "_restore_ticket" in job.__dict__:
                self._restore_release(job)
                self._forget_admission(job)
        rows = [
            j
            for j in self._driver_jobs.values()
            if POLICY.is_background(j.priority) and not _gave_way(j)
        ]
        if not rows or not PRESENCE.take_yield():
            return
        job = max(rows, key=lambda j: j.queued)
        started = bool(job.generated or job.stats.t_first)
        paused = False
        if started:
            with background_row():
                paused = (job.driver or self.driver).recovery.give_way(job)
        if not paused:
            self._remove_background_row(job)
        from .kernels.buffer_cache import release_pool

        release_pool()  # the row's buffers would stay pooled for the next restore
        if paused:
            engagement.count("background_row_paused_for_memory")
            return
        if started:
            engagement.count("background_row_ended_for_memory")
            self._emit(
                job,
                MemoryBusyError(
                    "this background request was stopped because an interactive request needed its memory",
                    BACKGROUND_RETRY_S,
                ),
            )
            return
        engagement.count("background_row_requeued_for_memory")
        logger.info(
            "Background row of %d prompt tokens back in the queue: an interactive request needs its memory",
            len(job.ids),
        )
        self._forget_admission(job)
        with self._lock:
            self._pending.insert(0, job)

    def _forget_admission(self, job: _Job) -> None:
        """``job`` as it was submitted: the next admission estimates, looks up and prefills it anew."""
        from .tool_call_grammar import ToolCallProcessor

        # it no longer prefills the checkpoints others wait for, and must not wait for its own
        self._prefix_producers = [x for x in self._prefix_producers if x[0] is not job]
        for name in (
            "_restore_ticket",
            "_restore_tried",
            "_prefetch_memo",
            "_prefetch_bypass",
            "_reply_covers",
            "_idle_released",
            "_wait",
            "_wait_over",
            "_published_asked",
        ):
            job.__dict__.pop(name, None)
        # ``_admit`` puts the guide's processor in again
        job.processors[:] = [
            p for p in job.processors if type(p) is not ToolCallProcessor
        ]
        job.driver = None
        job.mem_est = job.adopted_tokens = job.adopt_saved = 0
        job.adopt_probe, job.adopt_state = (0, 0), None
        job.mem_held_at = job.idle_held_at = 0.0
        job.reference_only = False
        st = job.stats
        st.t_admit = st.t_prefill_start = st.t_prefill_end = 0.0
        st.prefill_done = st.prefill_total = st.cached_tokens = 0
        st.cache_tier = st.cache_reload_ms = st.cache_device = None

    def _holds_interactive_reply(self) -> bool:
        held = self._decode_pending_job()
        return held is not None and not POLICY.is_background(held.priority)

    def _busy_for_decode_store(self) -> bool:
        with self._lock:
            return bool(self._pending) or bool(self.__dict__.get("_driver_jobs"))

    def _flush_decode_cache_if_idle(self, pending) -> None:
        """The idle timer's store, on the MLX thread: only if that reply is still held and
        nothing else is queued or running. Busy: asked again, so a reply that ended beside a long row still
        reaches the prefix cache (and its SSD tier) once the runner is idle."""
        if self.__dict__.get("_decode_pending") is not pending:
            return
        if self._busy_for_decode_store():
            self._arm_decode_timer()
        else:
            self._flush_decode_cache(keep_refused=True)

    def _drive_slice_body(self, resubmit: bool) -> None:
        # Jobs already popped from ``_pending`` live only in these locals until they are
        # admitted or re-queued; the failure handler below must still reach them.
        pending: list[_Job] = []
        waiting: list[_Job] = []
        cancelled_pending: list[_Job] = []
        try:
            self._follow_classes()
            with self._lock:
                cancelled_pending = [j for j in self._pending if self._stopped(j)]
                self._pending = [j for j in self._pending if not self._stopped(j)]
                active = list(self._driver_jobs.values())
                # A call still preparing on the MLX executor has no row yet.
                # Conservatively treat it as primary until its metadata arrives.
                preparing = self.inflight() > len(active) + len(self._pending)
                # a live conversation is interactive work of this runner: without it here the slices would take
                # their turns at rest (REST_S each), 1 s for a spoken second of fifty advances
                primary = self.duplex_ready() or POLICY.interactive_present(
                    (j.priority for j in [*active, *self._pending]), preparing
                )
                # nothing here but paused background rows: the interactive work is another runner's or not text
                rest = not primary
                primary = primary or PRESENCE.interactive_present()
                rest = rest and primary
                linger = settings.get("YUNSHU_BACKGROUND_LINGER_S")
                quiet = PRESENCE.quiet_s()
                now = time.perf_counter()
                pending = [
                    j
                    for j in self._pending
                    if POLICY.may_start(
                        j.priority, primary, quiet, linger, now - j.queued
                    )
                ]
                selected_ids = {id(j) for j in pending}
                self._pending = [j for j in self._pending if id(j) not in selected_ids]
                for j in pending:
                    if (
                        POLICY.is_background(j.priority)
                        or j.stats.queue_reason == "background"
                    ):
                        j.stats.queue_reason = j.stats.queue_detail = None
                for j in self._pending:
                    if (behind := j.__dict__.get("_wait")) is not None:
                        # its producer is paused too: standing still now is no stall
                        j.__dict__["_wait"] = (*behind[:3], time.monotonic())
                    j.stats.queue_reason = "background"
                    j.stats.queue_detail = (
                        "waits until no interactive request is served"
                    )
                background = sum(
                    POLICY.is_background(j.priority)
                    for j in [*active, *self._pending, *pending]
                )
            for job in cancelled_pending:
                self._restore_release(job)
                engagement.count("cancel")
                job.stats.finish_reason = (
                    "cancel"
                    if job.cancel_event is not None and job.cancel_event.is_set()
                    else None
                )
                self._emit(job, _DONE)
            alone = (
                len(pending) == 1
                and not POLICY.interactive_present(j.priority for j in active)
                and (not active or not POLICY.is_background(pending[0].priority))
                and self.inflight() - background <= 1
            )
            self._prefix_producers = [
                (j, points)
                for j, points in self._prefix_producers
                if not j.terminal
                and (
                    not j.stats.t_first
                    or any(self._late(j, n) == "join" for n in points)
                )
            ]
            admitted: list[_Job] = []
            blocker: _Job | None = (
                None  # held for memory long enough that nothing may delay it
            )
            for job in POLICY.admission_order(pending, time.perf_counter()):
                # A job leaves ``pending`` once it is admitted, parked in ``waiting`` or
                # terminal, so the failure handler below only reaches jobs not yet handled.
                cancelled = job.cancel_event is not None and job.cancel_event.is_set()
                if job.abandoned or cancelled:
                    # Never prefill a request nobody is waiting for.
                    self._restore_release(job)
                    job.stats.finish_reason = "cancel" if cancelled else None
                    engagement.count("cancel")
                    self._emit(job, _DONE)
                    pending.remove(job)
                    continue
                if blocker is not None and not BatchRunner._fits_beside(
                    self, job, blocker, [*active, *admitted]
                ):
                    # its restore arrays are memory the blocker is waiting for;
                    # page-cache warming needs no arrays and retains its lease
                    self._restore_pause(job)
                    job.__dict__.pop("_restore_tried", None)
                    job.stats.queue_reason = "memory"
                    job.stats.queue_detail = (
                        "waiting behind an earlier request that is held for memory"
                    )
                    waiting.append(job)
                    pending.remove(job)
                    continue
                # before every other judgment: a follower waiting for another row's checkpoint is looked at on every
                # slice, and the memory and SSD judgments walk its whole prompt, on the thread that prefills the leader
                if "_restore_ticket" not in job.__dict__:
                    try:
                        behind = self._prefix_wait(job)
                    except Exception as exc:
                        logger.exception("batch runner admission failed")
                        self._restore_release(job)
                        self._emit(job, exc)
                        pending.remove(job)
                        continue
                    if behind:
                        waiting.append(job)
                        pending.remove(job)
                        continue
                # somebody may have come while an earlier admission of this slice was at work (a long restore
                # is one call): a background turn does not start in front of them
                if (
                    POLICY.is_background(job.priority)
                    and PRESENCE.interactive_present()
                ):
                    self._restore_pause(job)
                    job.__dict__.pop("_restore_tried", None)
                    waiting.append(job)
                    pending.remove(job)
                    continue
                try:
                    with background_row(POLICY.is_background(job.priority)):
                        memory_hold = self._memory_wait(job, [*active, *admitted])
                except MemoryError as exc:  # refused: cannot fit even alone
                    self._restore_release(
                        job
                    )  # or its arrays stay and the smaller retry meets the same shortage
                    self._emit(job, exc)
                    pending.remove(job)
                    continue
                if memory_hold:
                    self._keep_restore_source(job)
                    if blocker is None and POLICY.blocks_later(
                        job.priority,
                        time.perf_counter()
                        - (getattr(job, "mem_held_at", 0.0) or time.perf_counter()),
                    ):
                        blocker = job
                    waiting.append(job)
                    pending.remove(job)
                    continue
                try:
                    if self._ssd_wait(job, [*active, *admitted]):
                        waiting.append(job)
                        pending.remove(job)
                        continue
                    admitted.append(job)
                    self.__dict__["_admitting"] = True
                    try:
                        with background_row(POLICY.is_background(job.priority)):
                            self._admit(job, alone)
                    finally:
                        self.__dict__["_admitting"] = False
                        self._restore_release(
                            job
                        )  # the lookup in ``driver.add`` has taken the arrays over (or not)
                    self._track_prefix_producer(job)
                    if not POLICY.is_background(job.priority):
                        self.ledger.note_interactive_grant(job.mem_est)
                except Exception as exc:
                    logger.exception("batch runner admission failed")
                    self._restore_release(job)
                    self._emit(job, exc)
                pending.remove(job)
            runs = (
                any(
                    not (primary and POLICY.is_background(j.priority))
                    for j in self._driver_jobs.values()
                )
                or self.duplex_ready()
            )
            idle_hold = not (
                admitted or runs or self.__dict__.get("_restore_tickets")
            ) and any(
                getattr(j.stats, "queue_reason", None) == "memory" for j in waiting
            )
            if waiting:
                with self._lock:
                    self._pending = waiting + self._pending
                waiting = []
            pending = []
            try:
                self._shed_under_pressure()
            except Exception as exc:
                logger.warning(
                    "pressure shedding failed (%s)", type(exc).__name__, exc_info=True
                )
                fallbacks.record("pressure_shed_failed", repr(exc))
            if self.__dict__.get("_ending_background"):
                self._end_background()
            if PRESENCE.memory_wanted():
                self._yield_background()
            self._chunk_short = False  # the next step asks again
            # asked again: admission above may have taken long, and a person may have come meanwhile
            primary = primary or PRESENCE.interactive_present()
            self._step_restore(primary)
            if self._driver_jobs or self.duplex_ready():
                with gpu_work():
                    self._step_driver(primary)
            # only turns that wait out the quiet time: leave the thread alone until then. Never beside somebody's
            # own request: a restore of theirs takes one step a slice
            lingering = (
                not (runs or admitted or self.__dict__.get("_restore_tickets"))
                and bool(self._pending)
                and all(POLICY.is_background(j.priority) for j in self._pending)
            )
            self._resting = rest or idle_hold or lingering
        except Exception as exc:
            logger.exception("batch runner step failed; failing active requests")
            # a reply kept for later may hold arrays the failed step was still writing (rows that keep their own
            # caches hand them over unevaluated): dropped, never stored and never pooled
            self.__dict__.pop("_decode_pending", None)
            for job in [*cancelled_pending, *pending, *waiting]:
                # a stopped job popped before the failure, and the job whose own release raised, still get their terminal
                try:
                    self._restore_release(job)
                except Exception as exc2:
                    logger.warning(
                        "restore release failed while failing a request", exc_info=True
                    )
                    fallbacks.record("restore_release_failed_on_fail", repr(exc2))
                self._emit(job, exc)
            # close every open window before the rows go: a transaction holds its row's whole cache
            for driver in (
                self.__dict__.get("driver"),
                self.__dict__.get("_background_driver"),
            ):
                batch = getattr(driver, "batch", None)
                if batch is not None:
                    try:
                        batch.abort()
                    except Exception as exc2:
                        logger.warning("window abort failed", exc_info=True)
                        fallbacks.record("window_abort_failed", repr(exc2))
            for job in self._driver_jobs.values():
                self._emit(job, exc)
                if self.driver is not None:
                    try:
                        (job.driver or self.driver).remove(job, failed=True)
                    except Exception as exc2:
                        logger.warning(
                            "driver.remove failed while failing the active requests",
                            exc_info=True,
                        )
                        fallbacks.record("driver_remove_failed", repr(exc2))
            self._driver_jobs.clear()
        self._after_slice(resubmit)


PRESSURE_WATCH_S = 2.0


def _watch_idle_pressure(ref: weakref.ref, stop: threading.Event) -> None:
    """The idle runner's pressure watch; holds the runner weakly, so it never keeps a dropped engine alive."""
    while not stop.wait(PRESSURE_WATCH_S):
        runner = ref()
        if runner is None:
            return
        try:
            runner._idle_pressure_check()
        except Exception as exc:  # noqa: BLE001
            fallbacks.record("idle_pressure_check_failed", repr(exc))
        del runner


def release_idle_holders() -> int:
    """The LLM runner's idle service (run by the idle trim before the buffer pool is cleared): holders that only pay off while a
    client is active. Returns the bytes of prompt-end replay blocks it dropped."""
    from . import ane_ffn_runtime
    from .kernels.buffer_cache import clear_restore_buffers
    from .round_driver import replay as driver_replay

    ane_ffn_runtime.release_idle()
    held = driver_replay.resident_bytes()  # exact-repeat blocks, up to 768 MiB
    driver_replay.clear()
    clear_restore_buffers()
    return held


@dataclass
class RowParams:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    seed: int | None = None
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.0
    xtc_special_tokens: list | None = None
    typical_p: float = 1.0
    mirostat: int = 0
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1


# a refused reply kept for its follow-up: over this size it waits this long at most
KEPT_REPLY_LARGE_BYTES = 1 << 30
KEPT_REPLY_LARGE_S = 600.0


_DONE = object()
# ``Retry-After`` of a background row stopped for an interactive request's memory
BACKGROUND_RETRY_S = 30
_STOPPED = "the engine is unloading; the request was stopped"


# pause between two looks at the host while a request waits with nothing else to run
# Undelivered tokens a job may hold before it is cancelled (slow / stuck client).
# the longest a row waits for the SSD writer before it ends for memory
CHUNK_WAIT_S = 5.0
# after a shed that gave no memory back, the pressure path leaves the cache alone this long
SHED_STALL_S = 3.0
OUT_LIMIT = 65536
# a finished reply's decode cache is copied into the APC once the runner has been idle this
# long (or at once when its follow-up arrives): a request sent right away does not wait on it
DECODE_STORE_IDLE_S = 0.25
# The largest reply cache copied out of the shared slots while other rows wait on the step, so their pause stays
# under 50 ms. Measured 2026-12-24 on the M5 Max (per-layer contiguous slice + eval, job 1223-232708), first copy /
# warm median: 1 GiB 35 / 18 ms, 2 GiB 60 / 17 ms, 4 GiB 82 / 24 ms, 8 GiB 185 / 44 ms. A finished reply's copy is
# usually a first one (a fresh buffer), so the bound follows that column.
BESIDE_COPY_MAX_BYTES = 3 << 29  # 1.5 GiB, about 10K tokens of a 27B
# how often one request may change its driver: a move copies the state of a packed row while all others wait (257 ms at
# 24,000 words of a 2B), and a client could ask for one at every step
MOVE_EVERY_S = 1.0


def _held_rows(c) -> int | None:
    """Rows a reply's attention cache holds. KVCache: an int offset; the lane's single-row
    BatchKVCache: _idx past its left padding; None for a cache without keys."""
    if getattr(c, "keys", None) is None:
        return None
    idx = getattr(c, "_idx", None)
    pad = getattr(c, "left_padding", None)
    if idx is not None and pad is not None:
        return int(idx) - int(pad.reshape(-1)[0].item())
    off = getattr(c, "offset", None)
    if off is None:
        return None
    return int(off) if isinstance(off, int) else int(off.reshape(-1)[0].item())


# Spare keys a reply's standing copy keeps past its rows: its follow-up appends its new message in
# place when it fits (no restore copy; prefill attention reads the same bits at any KV capacity, probe
# 1112-233219-00-fu-kv-stride-probe). 128 MiB per 27B reply; a longer message pays the one copy its
# own prefill (> 2 s) dwarfs. Only the standing copy has it: the cut-out and the stored checkpoint stay
# exact (a cut-out with this room raised the 96K memory-suite peak by 7 GiB, fu-mem-attrib 2026-11-13).
STANDING_ROOM = 2048


def _own_row(caches: list) -> list | None:
    """The finished row's own caches for its follow-up, without copying their K/V, or None (another layout: the row
    snapshot). Upstream's snapshot takes each cache apart and evaluates slices of it: 18 to 22 ms at 150K tokens on
    Qwen4, and for a plain cache with spare room a second copy of all the K/V that has lost that room. A row's caches
    hold that row alone, so new cache objects over the same arrays are the same state; their offsets are their own."""
    import copy

    from mlx_vlm.models.cache import ArraysCache, KVCache

    from .arch import registry

    # plain caches and the subclasses a family declares that hold their K/V the same way (Qwen4's)
    kv = {KVCache, *registry.collect("defer_cache_types")}
    out: list = []
    for c in caches:
        if type(c) is ArraysCache:
            out.append(c.extract(0))
        elif type(c) in kv and c.keys is not None and c.keys.shape[0] == 1:
            out.append(copy.copy(c))
        else:
            return None
    return out


def _refused_for_room(coordinator: Any) -> bool:
    """A sound unstored reply may stand: RAM pressure or an SSD gain deferral."""
    if not hasattr(coordinator, "offer_standing"):
        return False
    manager = getattr(coordinator, "manager", None)
    word = getattr(manager, "last_store_refusal", None)
    return word in getattr(manager, "NO_ROOM_REFUSALS", ()) or (
        word is not None and bool(getattr(manager, "last_store_deferred", False))
    )


def _standing_plan(caches: list) -> str | None:
    """How the idle store can leave a reply standing for its follow-up: "own" (the caches already
    have STANDING_ROOM spare keys, e.g. a DFlash row decoded in place: the APC copies them as before
    and they stand), "copy" (exact cut-out caches: the APC keeps them as they are, and the one copy
    the store made before becomes the standing copy, with room), None (another layout: as before)."""
    from mlx_vlm.models.cache import ArraysCache, KVCache

    spare: set = set()
    for c in caches:
        if type(c) is ArraysCache:
            continue
        if type(c) is not KVCache or c.keys is None or c.values is None:
            return None
        spare.add(int(c.keys.shape[-2]) - int(c.offset))
    if not spare:
        return None
    if min(spare) >= STANDING_ROOM:
        return "own"
    return "copy" if spare == {0} else None


def _standing_copy(caches: list, n: int) -> list | None:
    """New cache objects for a standing reply: K/V copied into buffers with STANDING_ROOM zero
    keys after the ``n`` rows (one layer at a time), recurrent state as separate handles (the
    follow-up's prefill replaces its cache's arrays: the stored checkpoint's must not change)."""
    import mlx.core as mx
    from mlx_vlm.models.cache import ArraysCache, KVCache

    from .apc_manager import single_native_arrays_row

    out: list = []
    for c in caches:
        if type(c) is ArraysCache:
            row = single_native_arrays_row(c)
            if row is None:
                return None
            out.append(row)
            continue
        kv = KVCache()
        parts = []
        for a in (c.keys, c.values):
            pad = mx.zeros((*a.shape[:2], STANDING_ROOM, a.shape[3]), dtype=a.dtype)
            parts.append(mx.concatenate([a[..., :n, :], pad], axis=2))
        mx.eval(*parts)
        kv.keys, kv.values = parts
        kv.offset = n
        out.append(kv)
    return out


def _stage_standing(group: Any, job: Any, caches: list, *, copy: bool = False) -> bool:
    """After the idle store, leave the reply standing for its follow-up, which then resumes it in
    place: no restore copy (40 ms of a 33K follow-up's 51 ms lookup, 2026-11-12), while the stored
    checkpoint still serves a retry or a branch. Memory as before: the reply's buffers held standing
    went to the restore pool; with ``copy`` the store kept them and this copy is the one the store
    used to make. This is the one reply slot already held by the runner, regardless of the allocator
    pool's limit. The next reply, memory pressure or idle trim releases it. Once staged its allocated
    arrays are live memory, with no outstanding handover allocation to bill again."""
    coordinator = getattr(group.gen, "apc", None)
    offer = getattr(coordinator, "offer_standing", None)
    if offer is None:
        return False
    held = {n for n in (_held_rows(c) for c in caches) if n is not None}
    if len(held) != 1:
        return False
    n = next(iter(held))
    # "own": plain single-row caches the APC copied: they stand as they are (a row snapshot would
    # view them cut to their rows and drop the room)
    rows = _standing_copy(caches, n) if copy else list(caches)
    if rows is None:
        return False
    salt = getattr(group, "driver_salt", None)
    salt = int(job.apc_salt or 0) if salt is None else int(salt)
    reply = getattr(group, "reply_tokens", None)
    if reply is None:
        reply = list(_keys(job)) + list(job.generated)
    offer(reply[:n], rows, extra_hash=salt)
    logger.info("decode cache standing after its store: %d tokens", n)
    return True


def _gave_way(job: Any) -> bool:
    """The job's row gave its memory up and waits (``recovery.py``)."""
    recovery = getattr(getattr(job, "driver", None), "recovery", None)
    return recovery is not None and any(
        r.req.handle is job for r in list(recovery.paused)
    )


def _priority_now(job: _Job) -> int:
    return event_priority(job.cancel_event, job.priority)


@dataclass
class _Job:
    ids: list[int]
    max_tokens: int
    greedy: bool
    sampling: RowParams | None
    use_draft: bool
    logprobs: bool
    top_logprobs: int
    processors: list
    prompt_kwargs: dict | None
    salt: int | None
    seed: int | None
    cancel_event: Any
    stats: RunStats
    prompt_logprobs: int | None = None
    priority: int = 0
    subagent: bool = False  # yields its place in the queue (``Policy.admission_order``)
    moved_at: float = float("-inf")  # when it last changed its driver
    stands_since: float = 0.0  # it stands still for others since then
    stood: float = 0.0  # how long since its last token
    contended: bool = False  # another request ran at any point of this one's life (its prefill time is not alone-speed)
    queued: float = 0.0
    last_service: float = 0.0
    driver: Any = None
    cache_plan: dict | None = None
    cache_store: bool = (
        True  # False: look the prefix up, store nothing (X-Yunshu-Cache-Store)
    )
    # admitted on an estimate without the checkpoint flush because its final checkpoint is a reference checkpoint (no copy): if that
    # checkpoint cannot be taken the request stores none instead of copying beyond its estimate
    reference_only: bool = False
    # the client sent the chat history back with its reasoning (True), without any (False); None: no history
    client_echoes_reasoning: bool | None = None
    apc_salt: int | None = None
    adapter: str | None = None  # LoRA adapter id of the request
    cache_salt: str | None = None  # the client's own prefix-cache partition
    speech_tap: Any = None  # round_driver.speech_tap.SpeechTap of a speech (Talker) row
    load: Any = None  # the model load it is a part of (``memory_ledger.current_load``)
    scope: Any = (
        None  # the lease scope of its request or session (``serving/lease_scope.py``)
    )
    out: queue.Queue = field(default_factory=queue.Queue)
    wake: Any = (
        None  # called after each queued item (an event-loop consumer, aiter_tokens)
    )
    start: float = 0.0
    abandoned: bool = False
    budget: Any = None
    allow_draft: bool = False
    ngram: bool = False  # n-gram speculation requested (generic layer, greedy rows)
    guide: Any = None
    terminal: bool = False
    overflowed: bool = False
    first_delivery: threading.Event | None = None
    first_delivery_waited: bool = False
    mem_est: int = 0  # bytes the memory gate reserved for this request (KV + workspace)
    adopted_tokens: int = 0  # prompt tokens the lookup adopts in place from the resident tip (not in mem_est)
    adopt_saved: int = 0  # the bytes taken off mem_est for them, billed back if the lookup does not adopt
    mem_rev: int = 0  # the gate measurement mem_est was computed from (MemoryGate.rev)
    flush_off: bool = False  # admitted without its checkpoint's flush copy
    adopt_probe: tuple = (0, 0)  # the last answer of the adoption probe ...
    adopt_state: Any = None  # ... and the cache state it was asked in
    mem_held_at: float = 0.0
    idle_held_at: float = 0.0  # first hold with nothing else running (bounded)
    generated: list = field(
        default_factory=list
    )  # emitted token ids (the decode cache's tail)


def _keys(job: Any) -> list[int]:
    """The ids the prefix cache stores and looks up: ``ids``, or a media prompt's content keys (``media_keys``)."""
    return media_keys.prompt_keys(getattr(job, "prompt_kwargs", None)) or job.ids
