# Upstream (inspired): ashhart/TensorFold (MIT) src/tensorfold/engine/lane_engine.py, src/tensorfold/engine/lane_family.py @ 34bae79a
"""Round driver: rows advance in packed forwards, prefill and decode interleaved.

See frontend/docs/developers/round-driver.mdx. Each step is one forward of one kind:

- a **decode step**: every decoding row's window (pending token + drafts) in
  one launch per layer (``decode_batch.DecodeBatch``: shared KV slot buffers and GDN
  state arrays);
- a **prefill step**: fixed ``chunk``-token chunks of waiting prompts —
  several prompts in one forward, each on its own caches — up to
  ``idle_budget`` tokens when no row decodes, and one capped chunk while rows
  decode (SPEC-65: the cap is the default ``CHUNK``, so a span beside decoding
  rows can never be a whole long atom's forward — a decode round runs between
  spans; the atom grid itself is unchanged, and alone the idle budget is never
  below one atom, so a alone prefill plans exactly the spans it always did).
  A prompt that completes joins the decode batch.

While rows decode and prompts wait, prefill and decode steps alternate
one-to-one, so the chunk size sets the trade between the waiting prompt's
TTFT and the decoding rows' rate (27B, 4 rows + a 16K prompt: decode rows and
a prefill chunk packed into one forward measured no better than alternating
separate forwards at the same chunk size, docs/research/runs/
2026-09-29-fused-prefill/, so steps stay single-kind). A decode step:

1. runs one forward over the rows' windows (right-padded to the longest) and
   one LM-head call over the real window positions;
2. samples: greedy rows take the argmax of every window position and keep the
   drafts up to the first mismatch plus the target's token there; sampled rows
   with a keyed sampler draw every window position at its generation index
   (kept while equal to the draft), rows with logits processors run one
   token a step through their own sampler / processors (never drafting);
3. commits each window (KV lengths advance, rows that kept part of a window
   continue their GDN state from that position), runs stop / length checks;
4. keeps every draftable row's MTP head current with the kept positions, then
   drafts for the next step with the cost-aware allocation (``allocate``) over
   the measured step cost curve.

The driver never looks at other rows to decide a row's tokens: greedy output is
the same alone, in any batch, with any draft depth (row-invariant forward).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import logging
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace
from typing import Any, cast

import mlx.core as mx
import numpy as np

from yunshu_engine.blocks import span
from yunshu_engine.blocks.span import Segment
from yunshu_engine.round_driver import replay

from .. import (
    engagement,
    expert_stream,
    fallbacks,
    fn_ttft,
    gpu_window,
    hit_stages,
    keyed_sampling,
    media_keys,
    module_cache,
    settings,
    stall_reporter,
)
from ..blocks.head import draw_logits, row_logprobs, top_logprobs_device
from ..blocks.linear import ONE_ROW_HITS
from ..blocks.speculative import Proposal, accept, commit_rows
from ..cache_prefill import reserve_prompt_kv
from ..constrained_spec import (
    PENALTY_CONTEXT,
    forced_tokens,
    masks_every_row,
    plan_tree,
    take_fault,
)
from ..constraint_eos import GrammarDeadEndError
from ..kernels import preempt
from ..memory_admission import HalfWrittenError, out_of_memory
from ..prompt_ids import ids_array
from ..repeat_watch import RepeatWatch
from ..serving.work_scheduler import (
    DECODE_EARLY_TOKENS,
    DECODE_FIRST_BURST_S,
    decode_quantum,
)
from .allocate import CostCurve, allocate, chain
from .batch import MAX_WINDOW
from .contracts import (
    CHUNK_WAIT,
    Event,
    Item,
    PerRow,
    cache_buffers,
    static_rows,
    window_processed,
)
from .finite import NONFINITE_TOKEN, checked_tokens, safe_tokens
from .layer import language_model
from .recovery import Recovery, command_failed, device_failure
from .speech_tap import SpeechTap
from .stage_profile import RoundProfile

logger = logging.getLogger(__name__)

LIVE_SLICE_S = 0.02  # how long live rows run between two turns of the other rows

MAX_DECODE_TOKENS = MAX_WINDOW  # pending token + up to 7 drafts
FINISH_STEPS = (
    4  # extra prefill steps a step may run for rows within a chunk of their end
)
LONG_FROM = 16384  # positions from here on prefill in LONG_CHUNK atoms
LONG_CHUNK = 2048
CHUNK = 512  # default prefill chunk: fixed spans from the prompt start
SHORT_FIRST = 512  # a prompt with at most this many rows left runs before longer ones
# A prompt this much shorter than the longest waiting one also goes first (up to SHORT_JUMP_MAX
# rows): 1K prompts no longer wait out a whole 128K prefill (real-1104 mixed cell: 207-243 s).
SHORT_JUMP_RATIO = 3
SHORT_JUMP_MAX = 16384
SHORT_TIER_RATIO = 3  # a jumping step holds prompts within this factor of its shortest
SHORT_STREAK_MAX = (
    16  # after this many prefill steps of jumping prompts the oldest gets one
)
IDLE_BUDGET = 2048  # prefill tokens per prefill step when no row decodes
ACCEPT_PRIOR = 0.7  # per-depth draft acceptance before a row has history
ACCEPT_EMA = 0.15

# OPTION A (SPEC-67, lead 21:1x + 02:45): the headroom a published end-mode reference carries
# for the conversation's next turn. Measured: replay-b3's 13/13 billing-probe verdicts read
# "capacity < prompt" (e.g. "protected prefix 278912 capacity 278990 < prompt 295953") — the
# decode commits trim the buffers (KVCache.trim lowers the capacity to the logical length), so
# a reference published at row end carries no headroom and the adoption guard (capacity >= the
# next prompt) declined every turn (replay-b2/b3: 0 adoptions, 0 billings). The pad is the
# reference path's only copy: mx.pad allocates logical + allowance and copies the logical rows;
# the row is finishing (its caches are consumed at the publish) and the old buffer frees right
# after — the transient is ~2x for the copy's duration (~50 ms at a 19 GiB row, ~5 ms at a
# typical sub-budget row), and the entry's RAM-tier accounting grows by the allowance (~3%).
# 32768 tokens cover the next user turn (production edits observed at ~11.5K — a 2.8x margin;
# the reply is already inside the end-mode logical length). The serialize paths slice
# keys[..., :offset, :], so the pad tail never lands on disk; the guard reads keys.shape[2],
# which the pad lifts above the next prompt. End mode publishes at reply release;
# join mode publishes in _finish_join, on the step AFTER its first token was handed out.
REFERENCE_HEADROOM_TOKENS = 32768


def _padded_rows(a, allowance):
    """``a`` padded along its token axis (index -2) by ``allowance`` zero rows: the tail is
    never read (every serialize path slices ``[:offset]``) and an adopted row's first append
    writes within the capacity instead of regrowing (the zero-copy resume Option A buys)."""
    width = [(0, 0)] * a.ndim
    width[-2] = (0, int(allowance))
    return mx.pad(a, width)


def _reference_room(keys, values, short):
    """Optional room: commit both evaluated arrays together, or keep both originals.

    A refused allocation touched no live work. A failed Metal command may have
    invalidated work beside it and must still reach step recovery.
    """
    try:
        padded_keys = _padded_rows(keys, short)
        padded_values = _padded_rows(values, short)
        mx.eval(padded_keys, padded_values)
    except Exception as exc:
        if not out_of_memory(exc) or command_failed(exc):
            raise
        engagement.count("apc_reference_headroom_allocation_refused")
        logger.info("APC: optional reference room allocation refused: %s", exc)
        return keys, values, False
    return padded_keys, padded_values, True


def _affordable_headroom(
    row: _Row, caches: list, heads: list, prefix: int, headroom: int
) -> int:
    """``headroom`` when the padded checkpoint can stay in the RAM tier (only there can it be adopted) and the host has room
    for the pad (the growth plus one layer's second buffer), else 0: the checkpoint is published unpadded."""
    if not headroom or row.apc is None:
        return 0
    padded = growth = largest = 0
    for c in [*caches, *heads]:
        for name in ("keys", "values"):
            a = getattr(c, name, None)
            if a is None or getattr(a, "ndim", 0) < 3:
                continue
            per_row = a.nbytes / max(1, a.shape[-2])
            size = int(per_row * max(a.shape[-2], prefix + headroom))
            padded += size
            growth += max(0, size - a.nbytes)
            largest = max(largest, size)
    manager = row.apc.manager
    budget = getattr(manager, "memory_max_bytes", None)
    free = getattr(manager, "_memory_headroom", None)
    if (budget is not None and padded > budget) or (
        free is not None and growth + 2 * largest > free()
    ):
        engagement.count("apc_reference_headroom_unaffordable")
        logger.info(
            "APC: %d-token reference published without next-turn headroom (%.2f GiB padded; RAM budget or host headroom)",
            prefix,
            padded / 2**30,
        )
        return 0
    return headroom


probe_every = 8  # rounds between probes of an under-measured window width (lone row)
reprobe_every = 128  # rounds between re-probes of the stalest window width (lone row), trusted or not
# Observations a USABLE multi-row key may go unsampled before the staleness-triggered re-probe runs
# it out of turn (SPEC-27 basin fix): window 53's b_c2L poisoned key 6 waited 156 rounds because the
# cell's two `% reprobe_every` fires both died on the probe_min_rate guard (rates0 0.408/0.535 on
# long-context rows). Bounded: at most one staleness fire per stale_reprobe_after observations even
# if the round is overridden (a forced/ngram row runs its own length).
stale_reprobe_after = 32
probe_min_rate = (
    0.6  # first-draft acceptance below which a deeper window is not worth probing
)
COST_WARM_STEPS = 3  # decode steps a row runs before its step times feed the cost curve
LANE_ROWS = 128  # rows one lane-matmul call keeps row-invariant
# MLX's freed-buffer cache: long prompts allocate transient buffers of ever
# new sizes (KV growth, attention scores), and left unbounded the cache grew
# to ~95 GiB in a 4 x 32K run, after which every step took 5-10x as long
# (frontend/docs/developers/round-driver.mdx). The driver keeps it under this bound.
CACHE_LIMIT = 8 * 2**30


HEAD_LAZY_MAX = 512 << 20  # prompt hidden bytes a row's queued head prefill may retain


def _head_kv_token_bytes(row: Any) -> int:
    """K and V bytes one position adds across the layers of a row's MTP-head cache (0 before it holds buffers)."""
    total = 0
    for c in row.mtp_cache or ():
        # ``keys`` of a segmented cache merges its tail (a full copy): only the shape is wanted here
        buffers = c.kv_buffers() if hasattr(c, "kv_buffers") else None
        k = (
            buffers[0]
            if buffers
            else None
            if buffers is not None
            else getattr(c, "keys", None)
        )
        if k is not None and len(k.shape) == 4:
            total += 2 * int(k.shape[1]) * int(k.shape[-1]) * int(k.dtype.size)
    return total


def static_mask_only(processors) -> bool:
    """Every processor is a static token ban (``suppress_tokens`` / ``ignore_eos``): it never needs the
    token history or the logits, so a drafting row applies it to every verify row (``pure_at``, the same
    elementwise mask a plain row applies) and keeps its speculation."""
    return bool(processors) and all(
        getattr(p, "is_static", False) is True and hasattr(p, "pure_at")
        for p in processors
    )


def pipelinable_only(processors) -> bool:
    """Every processor is a pure function of the draw's index and the logits (``pipelinable``: logit bias, token masks with min_tokens /
    top-n-sigma): its next draw needs nothing the host reads from the previous token, so the row keeps its queued next step (a step
    drawn ahead counts as the next draw, in order)."""
    return bool(processors) and all(
        getattr(p, "pipelinable", False) is True
        or getattr(p, "feeds_device_token", False) is True
        for p in processors
    )


def draft_penalty(processors):
    """The frequency / presence penalty of a row that keeps drafting with one: the processors are static
    bans plus one ``GeneratedTokenPenalty`` (the non-thinking default ``presence_penalty`` 1.5 of the Qwen
    cards). A drafting row applies it to every window row over the window's own tokens (the serial
    ``window_row`` arithmetic, as the speculative lane does) and counts the tokens a round kept; anything
    else returns None."""
    from ..text_logit_processors import GeneratedTokenPenalty

    pens = [p for p in processors or () if isinstance(p, GeneratedTokenPenalty)]
    rest = [p for p in processors or () if not isinstance(p, GeneratedTokenPenalty)]
    if len(pens) != 1 or (rest and not static_mask_only(rest)):
        return None
    return pens[0]


def _mlx_closure(p) -> bool:
    return getattr(p, "__module__", "").startswith("mlx_lm.sample_utils")


def windowable(processors) -> bool:
    """Every processor can be applied to one row of a speculative window with nothing but that
    row's position and path: a pure mask (``pure_at``: token masks with min_tokens / top-n-sigma,
    logit bias), at most one ``GeneratedTokenPenalty`` (``window_row``), or an mlx-lm closure
    over the last tokens (repetition penalty)."""
    penalties = 0
    for p in processors or ():
        if hasattr(p, "pure_at") or getattr(p, "windowed_history", False):
            continue
        if hasattr(p, "window_row"):
            penalties += 1
            continue
        if _mlx_closure(p):
            continue
        return False
    return penalties <= 1


def generic_processors(
    processors, guided: bool = False, logprobs: bool = False
) -> bool:
    """Processors the row applies one window row at a time (``window_processed``): windowable,
    and not served by the device fast paths (static bans; one penalty over static bans,
    unguided, unreported). A reporting row always takes this path: the serial step applies the
    processors in the logits dtype and only then promotes to fp32 for the report."""
    if not processors or not windowable(processors):
        return False
    if guided or logprobs:
        return True
    return not static_mask_only(processors) and draft_penalty(processors) is None


def _report_lp(req, lp: mx.array, x: mx.array) -> mx.array:
    """Model logprobs before temperature/truncation; reporting never changes a draw."""
    if req.logprobs and x.dtype != mx.float32:
        return row_logprobs(x.astype(mx.float32))
    return lp


def _report(req, lp: mx.array, tok: mx.array):
    """The logprob report of a draw over the rows of ``lp`` [n, V]: ``[lp, (ids, values)]`` of the
    one row of a plain step, a ``PerRow`` of them for a window (an MTP chain)."""
    if not req.logprobs:
        return None
    n = int(lp.shape[0])

    def one(j: int) -> list:
        extra = [lp[j, tok[j]]]
        if req.top_logprobs > 0:
            engagement.count("fast_top_logprobs")
            extra += list(top_logprobs_device(lp[j : j + 1], req.top_logprobs))
        return extra

    return one(0) if n == 1 else PerRow(one(j) for j in range(n))


def _report_arrays(draws) -> list:
    """The device arrays of the logprob reports of ``draws`` (``(item, token, report)``): evaluated with the tokens, read back with them."""
    out: list = []
    for _, _, rep in draws:
        if rep is None:
            continue
        if isinstance(
            rep, list
        ):  # a plain row's report: [logprob, (ids, values)] arrays
            out.extend(rep)
    return out


def window_penalty(penalty, logits: mx.array, window: mx.array) -> mx.array:
    """``penalty`` on a chain window's rows ``logits`` [n, V]: row j counts the committed tokens plus
    ``window[: j + 1]`` (the tokens fed up to it), the counts ``window_row`` builds, then the same
    elementwise ``_apply`` on each row."""
    vocab = int(logits.shape[-1])
    tokens = window.reshape(-1).astype(mx.int32)
    n = int(tokens.shape[0])
    valid = ((tokens >= 0) & (tokens < vocab)).astype(mx.float32)
    hits = (
        mx.zeros((n, vocab), dtype=mx.float32)
        .at[mx.arange(n), mx.clip(tokens, 0, vocab - 1)]
        .add(valid)
    )
    counts = penalty._counts(vocab)[None] + mx.cumsum(hits, axis=0)
    return cast(mx.array, penalty._apply(counts, logits))


def ahead_penalty(penalty, logits: mx.array, pending: int, feed: mx.array) -> mx.array:
    """``penalty`` on the one row ``logits`` [1, V] of a plain step drawn ahead (``_queue_ahead``): the tokens fed up to it are the row's
    pending token and ``feed``, the token of the step still in flight on the device. The counts are the committed ones plus those two
    (what ``window_penalty`` builds for a two-token window's last row), as device arithmetic with nothing read back and no state
    changed: the host commits the pending token when it emits the step in flight."""
    vocab = int(logits.shape[-1])
    tokens = mx.concatenate(
        [mx.array([pending], dtype=mx.int32), feed.reshape(-1).astype(mx.int32)]
    )
    valid = ((tokens >= 0) & (tokens < vocab)).astype(mx.float32)
    counts = penalty._counts(vocab).at[mx.clip(tokens, 0, vocab - 1)].add(valid)
    return cast(mx.array, penalty._apply(counts, logits))


# eq=False: a request and a row are entities, compared by identity. The generated field-wise
# __eq__ made `row in self.rows` compare prompt kwargs holding mx arrays (pixel_values, audio
# features), which raised as soon as two media rows were live (2026-11-10, OCR A/B: 500s).
@dataclass(eq=False)
class Request:
    """What a row needs from the caller (the runner's job)."""

    ids: list[int]
    max_tokens: int
    sampling: Any = None  # RowParams (batch_runner) or None: greedy
    processors: list = field(default_factory=list)
    logprobs: bool = False
    top_logprobs: int = 0
    prompt_logprobs: int | None = None
    adapter: str | None = (
        None  # LoRA adapter id of this row (layers with ``caps.row_adapters``)
    )
    draft: bool = True  # greedy without processors / logprobs may draft
    guide: Any = None  # invariant tool-call guide, advanced on emitted tokens
    budget: Any = None  # mlx_vlm ThinkingBudgetCriteria (forces "\n</think>")
    handle: Any = None
    extra_hash: int = 0  # APC salt (model / processor identity)
    use_apc: bool = True  # the runner's capacity check for this prompt
    cache_store: bool = True  # False: look the prefix up, store nothing
    reference_only: bool = False  # admitted without the checkpoint flush copy: its final checkpoint is a reference checkpoint or nothing
    # Explicit cache seams (Anthropic ``cache_control``, rendered prompt-cache endpoints): the APC
    # coordinator's per-request policy (lookup points, checkpoint writes); None: automatic checkpoints.
    cache_plan: Any = None
    # Media prompt: [L, D] prompt embeddings (visual features scattered in), [3, L] mRoPE
    # positions and the decode position offset (``rope_deltas``); None / 0 for plain text.
    embeds: Any = None
    position_ids: Any = None
    rope_delta: int = 0
    # Generic layer only: the model's prompt inputs (``generic.PromptFeatures`` input: the runner's
    # ``get_input_embeddings(...).to_dict()`` or ``prepare_media`` output, dict of arrays).
    prompt_kwargs: Any = None
    media: bool = (
        False  # the prompt carries media (APC checkpoints take the media rules)
    )
    # n-gram speculation (generic layer, greedy and keyed-sampler rows; opt-in: per-request spec_decode or
    # YUNSHU_NGRAM_DEFAULT). Ignored where the row cannot take it (``RoundDriver.ngram_ok``).
    ngram: bool = False
    # Speech row (generic layer): a ``speech_tap.SpeechTap`` collecting the Thinker accept-layer hidden rows the Talker
    # reads at the prompt's media positions; a tap that needs them skips the prefix-cache lookup (rows are not cached).
    speech_tap: SpeechTap | None = None
    # A media prompt keyed by content (``media_keys``): ``ids`` with each image's placeholders replaced by ids of its
    # content. Only the prefix cache reads them.
    key_ids: list | None = None
    # the keys name each medium at its own position: a restored prefix may end in front of a later medium
    span_keys: bool = False


def _keys(req: Any) -> list:
    """The ids the prefix cache stores and looks up: the prompt's, or a media prompt's content keys."""
    keys = getattr(req, "key_ids", None)
    return cast(list, req.ids if keys is None else keys)


_REPUBLISH_EVAL_LOG_S = 0.2  # a row-end republish eval slower than this is logged with its split (SPEC-69 part 2)


@dataclass(eq=False)
class _Row:
    req: Request
    cache: list | None  # prefill caches (None once the row joined the batch)
    mtp_cache: list | None
    tm: Any = None  # fn_ttft stage timer (cold Flash-Next requests)
    stood_s: float = 0.0  # turns of other rows this row's prefill steps waited between (RunStats.wait_s)
    head_lazy: int = (
        0  # bytes of prompt HC states the head's queued (unevaluated) prefill holds
    )
    prompt_scores: list = field(default_factory=lambda: [None])
    done: int = 0  # prompt tokens prefilled
    pending: int | None = None  # committed token not yet in the cache
    generated: int = 0
    drafts: list = field(default_factory=list)  # host ints of this step's window
    draft_dev: Any = None  # the next window's drafts: a (maybe lazy) int32 array
    forced_windows: int = 0
    ngram_logged: bool = False
    adapter_bank: Any = None  # the bank holding this row's adapter reference
    propose_s: float = 0.0  # seconds the drafter took to propose this step's window
    ngram: Any = (
        None  # NgramDrafter of a generic-layer row that asked for n-gram speculation
    )
    nd: int = 0  # how many drafts ``draft_dev`` holds
    rates: list = field(default_factory=list)
    key: Any = None
    keyed: Any = None  # KeyedSampler of a sampled row that drafts
    base: int | None = None  # keyed-sampling seed constant (None: stateful key)
    miro: Any = None  # MirostatV2 of a mirostat row (its ``mu``): drawn on the host, one token a step
    context: list = field(default_factory=list)
    force: list = field(default_factory=list)  # the budget's next token
    finished: bool = False
    broken: bool = (
        False  # a failed window could not be undone: the row must not be stepped again
    )
    n: int = 0  # positions in the decode batch's KV (after joining)
    slot: int | None = None  # KV slot in the decode batch
    hslot: int | None = None  # KV slot in the MTP head's batch
    hn: int = 0  # positions absorbed by the MTP head (after joining)
    head_cache: list | None = (
        None  # the head's KV cut out of its slots as the row leaves finished
    )
    drafting: bool = False  # the row has an MTP head (prefill or batch)
    copy_run: bool = False  # this round's window is a copied run (the head's rates must not learn from it)
    hit: int = 0  # prompt tokens restored from the APC prefix cache
    ckpts: list = field(default_factory=list)  # APC checkpoint lengths ahead
    snap_ok: bool | None = (
        None  # every cache of the row can be snapshotted at a checkpoint (None: not probed)
    )
    salt: int = 0  # APC key of this row's cache layout
    apc: Any = None  # this row's APC coordinator (its checkpoint plan is per request)
    head_state: Any = None  # MTP head state of a just-joined row: its first draft
    penalty: Any = (
        None  # GeneratedTokenPenalty of a drafting / keyed row (applied per window row)
    )
    generic: bool = False  # processors applied per window row by ``window_processed``
    features: Any = None  # generic layer: ``generic.PromptFeatures`` of the prompt
    state: Any = None  # generic layer: ``generic.RowState`` (the model's per-row state)
    speech_tap: Any = (
        None  # the request's SpeechTap (generic.prefill reads it from the row)
    )
    ahead_logged: bool = False
    ahead_extra: Any = None  # the logprob report of the queued next draw (read back with its token, a step later)
    pipelined_counted: bool = False  # the engagement counter of a pipelined row with processors counts once per row
    ahead: Any = None  # plain row: the next step's token, already queued on the device
    # (prefix, per-cache recurrent snapshots) of a row that resumed a standing reply cache no
    # checkpoint holds: republished from its own buffers when it joins (_republish_restore)
    restore_point: Any = None
    # (prefix, per-cache snapshots, head copies, their evaluation targets) of the final planned checkpoint of a long prompt, taken when the
    # prefill passed it: the recurrent states and the indexer's arrays as they were then, and lazy copies of the head caches. The K/V is not
    # captured: once the row joins the decode batch its prefill buffers are free and move into the checkpoint (_republish_reference), no copy.
    reference_point: Any = None
    # the tip this row took over in the prefix cache (adopted: the entry retired), as a reference point at the adopted length:
    # republished only if the row ends unfinished, so a cancelled turn does not lose its conversation's tip
    adopted_point: Any = None
    # until when a chunk that does not fit may wait for evicted bytes on their way out (0: not waiting)
    memory_wait_until: float = 0.0
    memory_wait_extended: bool = False  # it had its one wait past the deadline
    models_asked_at: float = 0.0  # since when idle models are unloaded for its next chunk (``BatchRunner._models_go_for``)
    # the row ended on a fault event (grammar dead end): it leaves like a finished row, and nothing of its reply is stored
    faulted: bool = False
    window_keys: set = field(default_factory=set)
    replay_key: Any = None
    quarantined: bool = False  # non-finite target logits: no state may leave this row
    # its own processors or constraint raised: the row fails at its next event, the step goes on for the others
    code_fault: BaseException | None = None
    repeat: RepeatWatch | None = (
        None  # ends a looping reply (YUNSHU_REPEAT_STOP_TOKENS)
    )
    # the last planned checkpoint, taken inside the prompt's final span (no tail pass): ``span.cut`` does not cut there, the layers
    # record their sequence state at it (``span.rewind_scope``) and ``_store_inline`` stores it. 0: the plan cuts at every checkpoint.
    inline_at: int = 0
    # after a failed step (``recovery.py``): reply tokens the decode forward runs again, nothing of them is emitted
    replay: list = field(default_factory=list)
    replayed: bool = False  # the last round was one of these
    failures: int = 0  # failed steps since its last new token
    restarts: int = 0
    copy_restarts: int = 0  # those for a copy for a cache that failed
    pauses: int = 0
    queue_failures: int = 0  # next steps that could not be queued behind its token
    paused: bool = False
    paused_at: float = 0.0
    waiting_since: float = 0.0  # its first pause since its last new token
    # draws of a stateful sampling key: all, and those whose token is out
    key_draws: int = 0
    key_sent: int = 0
    # taken by a draw whose token is not out yet: a failed step gives them back
    force_drawn: list = field(default_factory=list)
    miro_was: Any = None
    kv_quantized: bool = False  # the row joined the decode batch on lossy quantized KV (auto / 2-4 bit): its reply cache is not stored


def _prefix(ids, n: int):
    """The first ``n`` ids as a view of the prompt's int32 array (one conversion per prompt)."""
    arr = ids_array(ids)
    return arr[:n] if arr is not None else ids[:n]


def round_readback(
    targets: list[mx.array],
    rows: list,
    used_drafts: list[int],
    *,
    read: Callable[[mx.array], list[int]] | None = None,
) -> tuple[list[list[int]], list[list[int]]]:
    """One host transfer for target windows and the drafts compared with them.

    The head's seed table stays on the device; callers select its last kept
    position there. Packing integer IDs adds no floating-point arithmetic.
    """
    arrays = [t.reshape(-1).astype(mx.int32) for t in targets]
    sizes = [int(t.size) for t in arrays]
    draft_arrays = [
        r.draft_dev[:n] for r, n in zip(rows, used_drafts, strict=True) if n
    ]
    packed = mx.concatenate([*arrays, *draft_arrays])
    values = cast(list[int], packed.tolist()) if read is None else read(packed)
    windows, drafts, at = [], [], 0
    for n in sizes:
        windows.append(values[at : at + n])
        at += n
    for n in used_drafts:
        drafts.append(values[at : at + n])
        at += n
    return windows, drafts


# Declared conditions that keep a decode step serial: host-side state the next step's inputs depend on.
PIPELINE_BLOCKERS = {
    "dflash": "the DFlash batch has its own step (next window depends on the accepted count)",
    "head": "a drafting row's next window depends on how many drafts the host accepts",
    "batch": "a row is not yet in the decode batch (the queued forward would miss it)",
    "ngram": "the n-gram proposer reads the emitted text",
    "force": "a forced token (thinking budget) is chosen on the host",
    "guide": "the grammar mask comes from the host-side guide state after each token",
    "processors": "logits processors that read the emitted context on the host (a pure mask or bias does not: pipelinable_only)",
    "budget": "the thinking budget counts tokens on the host",
    "sampling": "mirostat: its state (mu) is updated from each token on the host (keyed and random-key draws are pure in the draw index: pipelined)",
    "failed_step": "a row goes on after a failed step: its next token goes out before anything is queued behind it (or a queued step failed twice in its reply)",
    "penalty": "a drafting, n-gram or generic-layer penalty row: its counts are updated on the host after each token (a plain keyed row counts on the device: ahead_penalty)",
}


def _row_broke(row: _Row, exc: BaseException) -> None:
    """Record that one row's own code raised. A processor that reads a value evaluates the whole step's graph, so a GPU
    failure (timeout, hang, refused allocation) surfaces there too: that is nobody's own fault and goes up."""
    if device_failure(exc):
        raise exc
    logger.warning("a request's processor or constraint failed: %r", exc, exc_info=True)
    fallbacks.record("row_code_failed", repr(exc))
    exc.__traceback__ = None  # its frames hold the step's arrays
    row.code_fault = exc


def tree_targets(row: _Row, drawn: mx.array, shape, window: mx.array) -> tuple:
    """A draft tree's target tokens and their logprobs from its logits ``[1, nodes, V]``, after the row's grammar and
    processors: the grammar mask of every position on its path, then the processors one window row at a time in list
    order for a generic row (as the serial step draws it), else the static bans here and the penalty in the keyed draw.
    A raising matcher or processor is that row's own failure."""
    raw_drawn = drawn
    guide = row.req.guide
    try:
        if guide is not None and masks_every_row(guide):
            from ..tool_call_grammar import apply_bitmask

            masks = plan_tree(
                guide,
                window.reshape(-1).tolist(),
                shape.parents_array().tolist(),
            )
            drawn = apply_bitmask(drawn[0], masks)[None]
        if row.generic:
            drawn = window_processed(
                row.req.processors,
                drawn[0],
                row.context,
                row.generated,
                window.reshape(-1).tolist(),
                shape.parents_array().tolist(),
            )[None]
        else:
            drawn = static_rows(row.req.processors, row.penalty, row.generated, drawn)
    except Exception as exc:  # noqa: BLE001 - the request's own grammar or processor
        _row_broke(row, exc)

    normalizers: list[mx.array] = []

    def draw(penalty) -> tuple:
        normalizers.clear()
        return cast(
            tuple,
            keyed_sampling.tree_target_rows(
                drawn,
                shape,
                row.generated,
                row.keyed,
                SimpleNamespace(logprobs=row.req.logprobs),
                penalty,
                window,
                normalizers=normalizers,
            ),
        )

    try:
        tokens, lp = draw(None if row.generic else row.penalty)
        return checked_tokens(
            tokens,
            raw_drawn[0],
            normalizer=normalizers[0]
            if drawn is raw_drawn and row.penalty is None
            else None,
        ), lp
    except Exception as exc:  # noqa: BLE001 - the request's own penalty; the row is leaving either way
        _row_broke(row, exc)
        tokens, lp = draw(None)
        return checked_tokens(
            tokens,
            raw_drawn[0],
            normalizer=normalizers[0]
            if drawn is raw_drawn and row.penalty is None
            else None,
        ), lp


class RoundDriver:
    """Rows of one Qwen3.5-family target (projections converted to lane)."""

    copy_rows: Any = (
        None  # blocks.copy_draft.CopyRows when the layer certifies a copy chain
    )
    tree_targets = staticmethod(
        tree_targets
    )  # the family drafters reach it through the driver they are handed
    copied_rows: frozenset[int] = frozenset()
    _half_written = False  # see ``_writing``
    _one_row_seen = (
        0  # ONE_ROW_HITS at the last idle line (the line reports the burst's hits)
    )

    def __init__(
        self,
        model: Any,
        *,
        layer: Any,
        drafter: Any = None,
        dflash_drafter: Any = None,
        plain_verify: bool = False,
        stop_tokens=None,
        chunk: int | None = None,
        fixed_atoms: bool = False,
        apc: Any = None,
        apc_plan: Any = None,
        kv_format: str = "bf16",
        max_draft: int | None = None,
        row_drafters: Any = None,
        plan: Any = None,
    ):
        from ..arithmetic_id import EMPTY_PLAN
        from ..kernels.gdn_qk_eps import install_lossless_default

        # the model's layer plan: names the APC arithmetic and says whether every block runs split invariant
        # (stamped on each prompt Segment)
        self.plan = plan if plan is not None else EMPTY_PLAN
        self.plan_split = self.plan.split_invariant

        install_lossless_default(model)
        # Fixed prefill span per prompt (ROUND_PREFILL_CHUNK in engine.py). While rows
        # decode a prefill step is one span, so this is also the longest a
        # decoding row waits behind a prompt.
        self.chunk = int(chunk or CHUNK)
        self.idle_budget = max(IDLE_BUDGET, self.chunk)
        self._streamed = expert_stream.streams(
            language_model(model)
        )  # this driver's model streams its experts
        if self._streamed:
            # streamed experts are read once per step and layer: more spans per step, fewer reads of the same experts
            self.idle_budget = max(self.idle_budget, expert_stream.STEP_TOKENS)
        self._short_streak = 0
        # Atom size by absolute position (so it depends on the prompt alone, and a
        # session extended from a stored checkpoint continues on the same grid):
        # the attention re-reads the whole KV per query block, so 512-token blocks
        # cost +7 s of a 38 s 32K prefill; beyond LONG_FROM blocks are LONG_CHUNK.
        # ``fixed_atoms``: a family whose prefill peak grows with chunk x context (Traits.prefill_chunk) keeps its atom size at every position
        self.long_from = (
            LONG_FROM if self.chunk == CHUNK and not fixed_atoms else 1 << 60
        )
        self.long_chunk = LONG_CHUNK

        # called with a finished row before its K/V goes away (the runner
        # stores the reply's decode cache there)
        self.finish_hook: Any = None
        # ``(out of memory, a retry failed too)``: frees what the host can spare after a failed step (set by the runner)
        self.relief: Any = None
        # the drivers of the model (set by the runner): a failed command concerns the queued work of all
        self.others: Callable[[], list] | None = None
        # set by the runner: whether requests that go before every row of this driver are being served; whether the host has
        # room for a paused row
        self.yields_to: Callable[[], bool] | None = None
        self.room_for: Callable[[Any], bool] | None = None
        # beside other rows a slot row's cache is copied out only when this says there is room (None: always)
        self.reply_room: Callable | None = None
        self.model = model
        self.lm = language_model(model)
        # Placeholder ids of image / video / audio tokens (APC never cuts or restores across them)
        self._media_ids: set[int] = set()
        config = getattr(model, "config", None)
        if config is not None:
            try:
                from mlx_vlm import apc as _apc

                self._media_ids = set(_apc.multimodal_token_ids_from_config(config))
            except Exception:  # a model without media tokens
                self._media_ids = set()
        # the wrapper's own placeholder ids (a backbone config may omit them: Gemma 4)
        from ..media_ids import media_token_ids

        with contextlib.suppress(
            Exception
        ):  # a model object without a config (unit fakes)
            self._media_ids |= set(media_token_ids(model))
        self.stop_tokens = set(stop_tokens or ())
        # The model layer (round_driver/layer.py) owns the family's head, DFlash batch, default draft width
        # and decode set; the caller picks it (``REGISTRY.select`` or an explicit layer).
        if layer.lm is not self.lm:
            raise ValueError(
                "round driver: the layer is bound to another language model"
            )
        self.layer = layer
        # draft LM / Gemma-4 assistant drafters of the generic layer (``draftlm.RowDrafters``); n-gram otherwise
        self.row_drafters = row_drafters if layer.caps.ngram else None
        if layer.caps.ngram and (drafter is not None or dflash_drafter is not None):
            raise ValueError(
                "round driver: the generic layer takes no drafter and no Flash-Next model"
            )
        prev = mx.set_cache_limit(CACHE_LIMIT)
        if prev < CACHE_LIMIT:
            mx.set_cache_limit(prev)  # a tighter limit set by the host stays
        drafters = layer.drafters(
            model,
            drafter=drafter,
            dflash_drafter=dflash_drafter,
            plain_verify=plain_verify,
            kv_format=kv_format,
        )
        self.head: Any = drafters.head
        self.dflash: Any = drafters.dflash
        # drafts per round: the Qwen3.5 window is up to MAX_WINDOW - 1 positions, a Flash-Next window is the
        # pending token plus one draft (the packed verify's chain length; block 2 decodes fastest there)
        self.max_draft = int(max_draft if max_draft is not None else drafters.max_draft)
        # a lone row's wider default (the layer's declaration); an explicit block size is the user's own width
        self.solo_draft = (
            0 if settings.get("YUNSHU_MTP_BLOCK_SIZE") else int(drafters.solo_draft)
        )
        self.kv_format = kv_format
        # prompt-copy windows (blocks/copy_draft.py): the layer declares the widest chain its verify is certified for;
        # a head's rounds take a copied run through ``_draft``, a drafter batch asks the same block for its own rows
        self.copy_rows: Any = None
        self.copied_rows: frozenset[int] = (
            frozenset()
        )  # rows of the last head draft that took a copy run
        if drafters.copy_depth and (self.head is not None or layer.caps.ngram):
            from ..blocks.copy_draft import HEAD_MIN_MATCH, CopyRows, setting_depth

            depth = setting_depth(drafters.copy_depth)
            if depth >= 2:
                # a head's rounds, or the model-free rows (n-gram, opt-in) of the generic / dense layers
                self.copy_rows = CopyRows(
                    depth,
                    min_match=HEAD_MIN_MATCH,
                    needs_head=self.head is not None,
                    # every window verifies a sampled row through its keyed sampler, so a sampled row may copy
                    sampled=True,
                    label="head" if self.head is not None else "n-gram",
                )
        # the drafter batch (DFlash rows own their step) replaces the layer decode set when there is one
        self.batch: Any = layer.decode_set(kv_format, self.dflash)
        # APC prefix cache (mlx_vlm ``APCManager``): a prompt starts from the
        # longest stored checkpoint (target KV + GDN state, plus the MTP
        # head's KV for rows that draft) and stores checkpoints at chunk
        # boundaries while it prefills.
        self.apc = None
        self._apc_manager = None
        if apc is not None:
            coordinator = self._new_coordinator(apc)
            if coordinator.enabled and coordinator.is_checkpoint:
                self.apc = coordinator
                self._apc_manager = apc
        # The checkpoint plan is a function of the prompt: the manager that stores, or (cache off) one that only plans.
        self._plan_manager = self._apc_manager
        if self._plan_manager is None and apc_plan is not None:
            coordinator = self._new_coordinator(apc_plan)
            if coordinator.enabled and coordinator.is_checkpoint:
                self._plan_manager = apc_plan
        if self._plan_manager is not None:
            # a divergence cut depends on the recent prompts (history), so only a split-invariant plan may take it
            self._plan_manager.divergence_cuts = bool(layer.aligned_spans)
        self.rows: list[_Row] = []
        from .duplex import DuplexRows

        self.duplex = DuplexRows()
        self._pending_join: list = []  # rows with their first token out, not yet in the decode batch
        self._pending_heads: dict = {}
        self._lazy_ids: dict[
            int, bool
        ] = {}  # row id -> its head prefill was left queued
        self._deferred_apcs: list = []  # coordinators holding captured, unflushed checkpoints
        self.failed: list = []  # (handle, exception) of rows the last step ended alone
        self.recovery = Recovery(self)
        # what the running step has handed out: a failure behind it must not lose it
        self._emitted: list[Event] = []
        self._prefill_rows: list = []  # the rows of the running prefill step
        # positions one decode window may replay: as many as the layer's window rows are certified equal to plain decode
        # (``max_draft`` is wider: a drafted window is judged token by token, a replayed one is taken as it is)
        self._replay_width = 1 + drafters.copy_depth if layer.caps.per_token_rows else 1
        self._prefill_open: list | None = (
            None  # the items of a prefill that has not evaluated yet
        )
        # ``(row, tokens) -> exception | None``, set by the runner: asked before a row's next prefill chunk
        self.chunk_gate: Callable | None = None
        # step cost by packed rows: a lone row's wide window and several rows' narrow windows pack the same rows but cost
        # differently (the mixers run per row), so a lone row keeps its own curve and the rest share one.
        # The shared curve is per verify dispatch path: a family whose kernels gate the fused verify
        # launch (Qwen4's measured-shape gate) prices a batched-regime step from the batched curve and
        # a per-row-regime step from the per-row curve, so a declined regime is priced from its own
        # measured steps, never from the batched curve's keys (SPEC-27 lead review 12-15: the
        # batched-phase key-10 price locked the served b_c4L into rotating 3-of-5-row picks). The
        # lone row's verify is the per-row loop whatever the gate says, so it keeps one curve (mode
        # None); a family without a gated dispatch also keeps one curve.
        self._costs: dict[tuple[int, str | None], CostCurve] = {}
        self._last_alloc: list[int] | None = (
            None  # the previous round's pick (depth hysteresis)
        )
        self._last_alloc_ids: tuple[int, ...] | None = (
            None  # the rows that pick was made for
        )
        self._ngram_untrimmable_logged = False
        self.steps = 0
        self.drafted = 0
        self.accepted = 0
        self._prefilled_last = False
        self._decode_credit = 0.0
        self.chain_ms = 0.0  # measured drafting cost per chain depth
        self._probe_calls = 0
        self._stale_reprobe_tick: int | None = (
            None  # curve tick of the last staleness fire
        )
        self._cost_skip = (
            0  # decode steps after a prefill step whose times are not recorded
        )
        self._chain_t = 0.0  # when the last chain was submitted
        self._chain_deep = 0  # its depth while it may still be running
        self._calls = 0
        self.decode_steps = 0  # telemetry since the batch last went idle
        self.pipeline_blocked = {}  # steps since idle that did not pipeline, by blocker
        self.step_s = 0.0
        self.gap_s = 0.0
        self._t_end = 0.0
        # per draft depth: drafted / landed (telemetry)
        self.depth_drafted = [0] * (MAX_DECODE_TOKENS - 1)
        self.depth_landed = [0] * (MAX_DECODE_TOKENS - 1)

    def _logits(self, hidden: mx.array) -> mx.array:
        """Logits of the target's hidden rows (Flash-Next: HC states through the mixer and the head)."""
        return cast(mx.array, self.layer.logits(hidden))

    def _new_cache(self) -> list:
        return cast(list, self.layer.new_cache())

    # ── rows ─────────────────────────────────────────────────────────────
    def add(self, req: Request) -> int:
        """Queue a row; returns the prompt tokens restored from the APC."""
        if len(req.ids) < 1:
            raise ValueError("round driver: empty prompt")
        if req.adapter and not self.layer.caps.row_adapters:
            raise ValueError(
                f"round driver: the {self.layer.name} layer cannot serve a per-request LoRA adapter"
            )
        with hit_stages.stage("flush"):
            self.flush_checkpoints()  # a lookup must see what earlier requests captured
        t_build = time.perf_counter()
        ngram = self.ngram_ok(req)
        keyed = None
        if (
            req.sampling is not None
            and (req.draft or ngram)
            and self._processors_draft(req.processors, req.logprobs, req.guide)
            and keyed_sampling.supports(req.sampling)
        ):
            # A sampled row drafts too (and draws the same tokens whether or
            # not it does): its token at generation index g is a
            # pure function of (logits, seed, g), so a draft is kept exactly
            # when serial sampling would have drawn it (keyed_sampling).
            seed = getattr(req.sampling, "seed", None)
            keyed = keyed_sampling.KeyedSampler(
                req.sampling,
                seed if seed is not None else int.from_bytes(os.urandom(8), "little"),
            )
        draft = bool(
            req.draft
            and self.can_draft
            and self._processors_draft(req.processors, req.logprobs, req.guide)
            and (req.sampling is None or keyed is not None)
        )
        row = _Row(
            req=req,
            cache=self._new_cache(),
            mtp_cache=self.head.make_cache()
            if draft and self.head is not None
            else None,
            rates=[ACCEPT_PRIOR] * (MAX_DECODE_TOKENS - 1),
            context=list(req.ids),
            speech_tap=req.speech_tap,
            repeat=RepeatWatch(limit)
            if (limit := int(settings.get("YUNSHU_REPEAT_STOP_TOKENS")))
            else None,
            drafting=draft,
            keyed=keyed,
            # a keyed row draws in the window branch (no ``_processed``) whether or not it drafts
            penalty=draft_penalty(req.processors)
            if draft or keyed is not None or ngram
            else None,
        )
        # engagement counters (once per request): which optimizations this row uses
        if self.kv_format == "int8":
            engagement.count(
                "kv_precision"
            )  # the row's KV lives in int8 slots (the lossy user option)
        if not req.cache_store:
            engagement.count("cache_store_opt_out")
        if req.budget is not None:
            engagement.count("thinking_budget")
        if req.speech_tap is not None:
            engagement.count("speech_rows")
        if req.adapter:
            engagement.count("lora_adapters")
        if draft or keyed is not None or ngram:
            if req.guide is not None:
                engagement.count("guided_spec")
            if row.penalty is not None:
                engagement.count("penalties_in_spec")
        if keyed is not None:
            engagement.count(
                "sampled_spec"
            )  # a sampled row drafts with the position-keyed sampler
        if ngram:
            row.ngram = self._ngram_drafter()
            st = getattr(req.handle, "stats", None)
            if st is not None:
                st.spec_mode = row.ngram.mode
            engagement.count(
                "draftlm_spec" if row.ngram.mode == "draft-lm" else "ngram_spec"
            )
        if self.layer.caps.upstream_rows and (draft or row.ngram is not None):
            engagement.count(
                "draft_family_coverage"
            )  # only a row a drafter was built for: a plain row never counts
        if (draft or keyed is not None or ngram) and generic_processors(
            req.processors, req.guide is not None, bool(req.logprobs)
        ):
            row.generic = True
            row.penalty = next(
                (p for p in req.processors if hasattr(p, "window_row")), None
            )
        seed = getattr(req.sampling, "seed", None)
        if req.sampling is not None and getattr(req.sampling, "mirostat", 0) == 2:
            from .. import sampler_math

            row.miro = sampler_math.MirostatV2(
                req.sampling.mirostat_tau, req.sampling.mirostat_eta, seed
            )
        if req.sampling is not None and keyed_sampling.supports(req.sampling):
            # Position-keyed draws, like the shared batch and the speculative lane.
            if seed is None:
                seed = int.from_bytes(os.urandom(8), "little")
            row.base = keyed_sampling.seed_base(seed)
        elif seed is not None:
            row.key = mx.random.key(int(seed))
        hit_stages.add("build", time.perf_counter() - t_build)
        with hit_stages.stage("admit"):
            self.layer.admit(row, req)
        self._restore(row)
        self._plan_inline(row)
        t_tail = time.perf_counter()
        vocab = self.head.vocab if self.head is not None and draft else None
        if vocab is not None:
            if self.rows:
                vocab.add_context(req.ids)
            else:
                vocab.set_context(req.ids)
        self.rows.append(row)
        stats = getattr(req.handle, "stats", None)
        if stats is not None:
            from ..spec_eligibility import add_details

            stats.used_draft = bool(draft or row.ngram is not None)
            stats.spec_mode = (
                row.ngram.mode
                if row.ngram is not None
                else ("dflash" if self.dflash is not None else "mtp")
                if draft
                else None
            )
            details = []
            if req.draft and not draft:
                details.extend(self.draft_refusals(req))
            if req.ngram and not ngram:
                details.extend(self.ngram_refusals(req))
            if not req.draft and not req.ngram:
                details.append("draft: disabled for this request")
            if req.guide is not None and settings.get("YUNSHU_JUMP_FORWARD"):
                if req.sampling is not None and row.keyed is None:
                    details.append(
                        "jump_forward: sampled windows need a position-keyed sampler"
                    )
                if req.budget is not None:
                    details.append(
                        "jump_forward: thinking_budget needs serial host state"
                    )
                if req.processors and not windowable(req.processors):
                    details.append(
                        "jump_forward: logits_processors cannot verify a window"
                    )
            add_details(stats, details)
            stats.spec_reason = (
                "drafting"
                if stats.used_draft
                else "request_ineligible"
                if not req.draft or self.can_draft or req.ngram
                else "no_drafter"
            )
        try:
            if req.adapter:
                # one reference for the row's life (released in ``_release``): another request's adapter load
                # cannot evict it mid-reply. The MLX thread runs one call at a time, so no load interleaves
                # with the admission itself.
                bank = getattr(self.lm, "row_adapters", None)
                if bank is not None:
                    if not bank.acquire_adapter(req.adapter):
                        # unregistered while the request was queued: it would raise inside step() and take every row
                        raise ValueError(f"LoRA adapter {req.adapter!r} is not loaded")
                    row.adapter_bank = bank
            self._ple_admit(row)
        except BaseException:
            # the request fails, so its row must not stay: nobody would ever remove it, and every later step
            # would run it (and raise again)
            self.rows.remove(row)
            self._release([row])
            raise
        hit_stages.add("tail", time.perf_counter() - t_tail)
        return row.hit

    def _ngram_drafter(self) -> Any:
        from .ngram import NgramDrafter

        return (
            self.row_drafters.make() if self.row_drafters is not None else None
        ) or NgramDrafter()

    # ── APC prefix cache ─────────────────────────────────────────────────
    def _new_coordinator(self, manager: Any):
        """The manager's own coordinator (Yunshu's stores only the planned
        checkpoints, not every span cut) or upstream's for a stock manager."""
        bind = getattr(manager, "coordinator", None)
        if callable(bind):
            return bind(self.lm)
        from mlx_vlm.apc_coordinator import APCCoordinator

        return APCCoordinator(manager, self.lm)

    @property
    def can_draft(self) -> bool:
        return self.head is not None or (
            self.dflash is not None and self.dflash.can_draft
        )

    def ngram_ok(self, req: Request) -> bool:
        """Whether ``req`` takes the model-free n-gram drafter: the generic layer only (packed
        layers keep their batch-invariant tree verify), a greedy or keyed-sampler row without guide or thinking budget,
        with windowable processors. Logprobs do not exclude a row: the draw never depends on them and a
        window reports each row through its own one-row reduction (``row_logprobs``), the plain step's bits."""
        return not self.ngram_refusals(req)

    def ngram_refusals(self, req: Request) -> list[str]:
        from ..spec_eligibility import processor_refusal, sampler_refusals

        reasons = []
        if not req.ngram:
            reasons.append("ngram: disabled for this request")
        if not self.layer.caps.ngram:
            reasons.append(f"ngram: the {self.layer.name} layer has no n-gram drafter")
        reasons.extend(sampler_refusals(req.sampling))
        if req.guide is not None:
            reasons.append("guide: n-gram drafts cannot advance a grammar mask")
        if req.budget is not None:
            reasons.append(
                "thinking_budget: n-gram drafts cannot advance its host state"
            )
        if req.prompt_logprobs is not None:
            reasons.append(
                "prompt_logprobs: n-gram drafting is off while scoring the prompt"
            )
        if not windowable(req.processors):
            reasons.append(processor_refusal(req.processors))
        return reasons

    def draft_refusals(self, req: Request) -> list[str]:
        from ..spec_eligibility import processor_refusal, sampler_refusals

        reasons = []
        if not req.draft:
            reasons.append("draft: disabled for this request")
        if not self.can_draft:
            reasons.append("draft: no drafter is attached to this model")
        reasons.extend(sampler_refusals(req.sampling))
        if not self._processors_draft(req.processors, req.logprobs, req.guide):
            reasons.append(processor_refusal(req.processors))
        return reasons

    def _ngram_window(self, row: _Row) -> list[int]:
        """The drafts of this step's window for an n-gram row. Every greedy row drafts its own window (a
        generic row has its own cache and its own upstream call, so rows do not couple in rollback), cut
        back by ``trim`` or a cache transaction; a drafter that reads the whole batch (``lone_only``) only
        drafts alone. Caches that cannot roll back decode plain."""
        row.copy_run = False
        if row.ngram is None or row.force:
            return []
        if row.ngram.lone_only and len(self.batch.rows) != 1:
            return []
        if row.ngram.needs_target_cache:
            row.ngram.cache = row.cache
        widest = max(
            row.ngram.k, self.copy_rows.depth if self.copy_rows is not None else 0
        )
        if not self.batch.can_trim(widest + 1, row):
            # this row can never draft: drop its drafter, so no hidden states are tapped or kept for it
            fallbacks.record("spec_cache_cannot_trim", row.ngram.name)
            row.ngram = None
            if not self._ngram_untrimmable_logged:
                self._ngram_untrimmable_logged = True
                logger.info(
                    "Round driver n-gram speculation off: the model's cache cannot trim"
                )
            return []
        room = min(row.ngram.k, row.req.max_tokens - row.generated - 1)
        began = time.perf_counter()
        # a long repeat of the row's own context (prompt-copy, blocks/copy_draft.py) replaces the n-gram proposal for
        # a round; the verify is the same window forward, so the committed stream is the plain one
        run = self.copy_rows.propose(row) if self.copy_rows is not None else []
        row.copy_run = bool(run)
        drafts: list[int] = run or row.ngram.propose(row.context, room)
        row.propose_s = time.perf_counter() - began
        if drafts and not row.ngram_logged:
            row.ngram_logged = True
            logger.info(
                "Round driver %s window engaged: %d drafts", row.ngram.name, len(drafts)
            )
        return drafts

    def _processors_draft(self, processors, logprobs=False, guide=None) -> bool:
        """A row with these processors may draft: none, static token bans (every verify row gets the
        same ban, DFlash and MTP rows alike), or bans plus one frequency / presence penalty without
        logprobs or a guide (``draft_penalty``, as the speculative lane's ``tree_penalty``)."""
        # pure masks, repetition penalty, one frequency / presence penalty, in any order, with
        # or without a guide or logprobs: applied one window row at a time
        # (``window_processed``; fast device paths for static bans and one penalty)
        return windowable(processors)

    def will_draft(self, *, sampling, processors, logprobs, draft: bool) -> bool:
        """Whether a request with these fields gets an MTP head row (as ``add``)."""
        return bool(
            draft
            and self.can_draft
            and self._processors_draft(processors, logprobs)
            and (sampling is None or keyed_sampling.supports(sampling))
        )

    def apc_salt(self, extra_hash: int, drafting: bool, ngram: bool = False) -> int:
        """APC key of this driver's cache layout. Entries carry the head's KV only
        for rows that draft and come from this driver's numerics, so they are kept
        apart from the upstream runner's entries; the prefill arithmetic (NAX /
        chunked GDN) is part of the key, a checkpoint is not read back by a run
        without those kernels."""
        from .. import arithmetic_id
        from ..kernels import nax_prefill, norm_dtype

        if self.dflash is not None and self.head is None:
            # DFlash rings are request-local proposal state, not target APC KV (a dmtp lane also keeps the head's KV)
            drafting = False
        arith = arithmetic_id.gdn_id(self.plan) + (
            nax_prefill.arithmetic_id() if nax_prefill.enabled() else "lane"
        )
        arith += self.layer.apc_suffix()
        if drafting and norm_dtype.narrowed(getattr(self.head, "drafter", None)):
            # head K/V an earlier version stored in fp32 cannot be appended to in bf16
            arith += ":head-bf16"
        narrowed = getattr(self, "_narrowed", None)
        if narrowed is None:  # asked once: it walks every module
            narrowed = self._narrowed = norm_dtype.narrowed(getattr(self, "lm", None))
        if narrowed:
            # the target's fp32 norms now hand on bf16: its K/V and numerics are not those of earlier entries
            arith += ":narrow-norms"
        if ngram:
            # T>1 windows round differently from T=1 on stock kernels: their replies stay out of the plain namespace
            arith += ":ngram"
        mix = f"{extra_hash}:round-driver:{int(drafting)}:{arith}"
        return (
            int.from_bytes(hashlib.blake2b(mix.encode(), digest_size=8).digest(), "big")
            >> 1
        )

    def _row_media(self, row: _Row) -> set | frozenset:
        """The ids that mark media in the row's cache keys; empty for a text prompt."""
        keys = getattr(row.req, "key_ids", None)
        if keys is not None:
            return media_keys.key_media_ids(keys, self._media_ids)
        ids = row.req.ids
        return self._media_ids if not self._media_ids.isdisjoint(ids) else frozenset()

    def _checkpoints(
        self, coordinator: Any, row: _Row, media: set | frozenset, **kwargs: Any
    ) -> list[int]:
        """The checkpoint lengths of the row's prompt. With content keys the cuts need only stay outside the media
        runs (the coordinator's own media rule also asks for a text-only suffix, which would keep every cut behind the
        newest image); the coordinator moves them before it records what it may store."""
        # read by our coordinator (``divergence_point``); it asks for the same plan again when it stores
        coordinator.keep_prompt = row.req.cache_store
        keys = _keys(row.req)
        if not getattr(row.req, "span_keys", False):
            return cast(
                list[int], coordinator.checkpoint_lengths(keys, media, **kwargs)
            )
        manager = coordinator.manager
        align = (
            manager.align_prefill_boundary
            if getattr(manager, "aligned_points", False)
            else (lambda n: n)
        )
        lengths = coordinator.checkpoint_lengths(
            keys,
            frozenset(),
            cut=lambda n: media_keys.cut_outside_spans(keys, n, align),
            **kwargs,
        )
        return sorted(c for c in set(lengths) if c > 0)

    def _plan_only(self, row: _Row) -> None:
        """A row that neither looks up nor stores (cache off, no cache for it) still prefills on the span plan its
        prompt has with the cache on: cuts at the checkpoints a store could use, so cold == cache miss."""
        if self._plan_manager is None or row.req.cache_plan is not None:
            return
        ids = _keys(row.req)
        media = self._row_media(row)
        try:
            planner = self._new_coordinator(self._plan_manager)
            planner.media_checkpoint = row.req.embeds is not None or row.req.media
            floor = self._plan_manager.exact_cache_min_tokens
            row.ckpts = [
                c
                for c in self._checkpoints(planner, row, media, begin=False)
                if 0 < c < len(ids) and c >= floor
            ]
        except Exception as exc:
            logger.warning(
                "checkpoint plan failed; prefilling unplanned", exc_info=True
            )
            fallbacks.record("apc_plan_failed", lambda exc=exc: repr(exc))
            row.ckpts = []

    def _plan_inline(self, row: _Row) -> None:
        """Run the prompt's last checkpoint inside its final span when the layer can capture there (``inline_tail``) and nothing
        else needs the cut: the tail pass after the checkpoint (a second forward of a few rows) is then not run."""
        row.inline_at = 0
        n = len(row.req.ids)
        if (
            not getattr(self.layer, "inline_tail", False)
            or not self.plan_split
            or self.dflash
            is not None  # the drafter's window ring is stored at the checkpoint (``_store_window``)
            or not row.ckpts
            or row.req.prompt_logprobs is not None
            or getattr(
                row.req, "reference_only", False
            )  # its final checkpoint is a reference checkpoint
            or self._streamed
        ):
            return
        c = max(row.ckpts)
        if 0 < n - c <= span.TAIL_ALIGN:
            row.inline_at = int(c)

    def _restore(self, row: _Row) -> None:
        """Start ``row`` from the longest stored checkpoint of its prompt and
        plan the checkpoints it stores on the way."""
        tap = row.req.speech_tap
        if tap is not None and tap.needs_full_prefill:
            engagement.count(
                "speech_tap_apc_bypass"
            )  # the tap rows are not in the cache: prefill the whole prompt
        if (
            self.apc is None
            or not row.req.use_apc
            or row.req.prompt_logprobs is not None
            or (tap is not None and tap.needs_full_prefill)
        ):
            self._plan_only(row)
            return
        ids = _keys(row.req)
        # one coordinator per row: its checkpoint plan is request state
        row.apc = self._new_coordinator(self._apc_manager)
        row.apc.media_checkpoint = row.req.embeds is not None or row.req.media
        row.apc.target_layers = len(row.cache or ())
        if row.req.cache_plan is not None:
            # the policy steers this coordinator's lookup and checkpoint plan (it is per row)
            row.apc.set_request(ids, row.req.cache_plan)
        with hit_stages.stage("salt"):
            row.salt = self.apc_salt(
                int(row.req.extra_hash),
                row.mtp_cache is not None,
                row.ngram is not None,
            )
        # A prompt with no media token (the usual one) needs none of the media checks, each of which
        # walks every prompt id in Python (~34K ids at 32K context, several times per lookup): one
        # C-level set test decides, and an empty media set makes every check trivially true / empty.
        media = self._row_media(row)
        counted = 0
        looked = 0  # tokens of a lookup that found a hit (its stats are taken back on a failure)
        try:
            from mlx_vlm import apc as _apc

            # A media prompt keyed by its whole content restores only a prefix that leaves a text-only suffix (the
            # media placeholders, whose embeddings are computed per request, lie inside the cached part), and no
            # checkpoint cuts a media span (main: PromptProcessingBatch callbacks). Content keys (``media_keys``)
            # need no such rule: the row brings the embeddings of its whole prompt and the keys bind each image.
            keyed = bool(getattr(row.req, "span_keys", False))
            # one pass over the prompt, not one for each stored point the lookup asks about
            spans = _apc.media_token_spans(ids, media)
            media_end = max((end for _, end in spans), default=0)
            t_lookup = time.perf_counter()
            # the lookup asks for the plan too, before ``_checkpoints`` does
            row.apc.keep_prompt = row.req.cache_store
            hit = row.apc.lookup(
                ids,
                extra_hash=row.salt,
                safe_lookup_min=0 if keyed else max(0, media_end - 1),
                suffix_is_text_only=lambda n: keyed or n >= media_end,
                prefix_has_media=lambda n: bool(spans) and n > spans[0][0],
            )
            hit_stages.add("lookup", time.perf_counter() - t_lookup)
            assert row.cache is not None
            n = len(row.cache)
            want = n + (len(row.mtp_cache) if row.mtp_cache is not None else 0)
            warm = hit.get("warm_cache") if hit else None
            prefix = int(hit["prefix_len"]) if hit else 0
            looked = prefix
            if warm is not None and len(warm) == want and 0 < prefix < len(ids):
                from ..kernels import int8_kv

                row.cache = [
                    int8_kv.to_bf16_cache(c) if int8_kv.is_int8_cache(c) else c
                    for c in warm[:n]
                ]
                if row.mtp_cache is not None:
                    # SPEC-27 lever (f): restored head caches are fresh objects — the head
                    # re-flags them for its segmented-first append when its family has the
                    # segmented-tail machinery (the head lane's per-step trim otherwise makes
                    # every draft append re-copy the whole cache). The flag and its import
                    # live in the head class: round_driver is the shared path and carries no
                    # family reference (the head seam is the same duck-typed interface its
                    # make_cache/restore/join calls already ride).
                    restored = list(warm[n:])
                    flag_restored = getattr(self.head, "flag_restored", None)
                    row.mtp_cache = (
                        flag_restored(restored)
                        if flag_restored is not None
                        else restored
                    )
                row.done = row.hit = prefix
                # the hit is taken: the lookup's undo record lets go of an adopted entry (it held the row's own buffers)
                take_hit = getattr(row.apc.manager, "accept_lookup", None)
                if take_hit is not None and take_hit(prefix) is not None:
                    self._keep_adopted_tip(row, prefix)
                if hit.get("standing"):
                    row.restore_point = self._restore_point(row, warm, prefix)
                else:
                    # a long prefix served from the prefix cache can be evicted while this row runs (the prefill reserve of a 1M prompt asks
                    # the cache for the room): the state it resumed from is kept as a reference point, republished when the row finishes
                    self._reference_capture(row, prefix, restored=True)
                with row.apc.manager.lock:
                    row.apc.manager.stats.restored_tokens += prefix
                counted = prefix
            elif hit:
                # refused (layer layout or range): it served nothing, so it is not a hit
                row.apc.manager.retract_lookup(prefix)
            row.apc.prepare_prefill(
                [len(ids)], prefill_step_size=self.chunk, prefix_lengths=[row.hit]
            )
            with hit_stages.stage("window"):
                self._seed_window(row)
            t_plan = time.perf_counter()
            floor = row.apc.manager.exact_cache_min_tokens
            row.ckpts = [
                c
                for c in self._checkpoints(row.apc, row, media)
                if row.hit < c < len(ids) and c >= floor
            ]
            hit_stages.add("plan", time.perf_counter() - t_plan)
        except Exception as exc:
            logger.warning("APC lookup failed; prefilling from scratch", exc_info=True)
            fallbacks.record("apc_lookup_failed", lambda exc=exc: repr(exc))
            self.recovery.saw(exc)
            # it served nothing: its hit and matched-token stats are not a hit
            if looked:
                row.apc.manager.retract_lookup(looked)
            # Whatever was applied (warm cache, restore point) and the half-prepared coordinator
            # are dropped: the row prefills cold and stores nothing.
            row.cache = self._new_cache()
            if row.mtp_cache is not None:
                row.mtp_cache = self.head.make_cache()
            row.hit = row.done = 0
            row.restore_point = None
            if self.dflash is not None:
                self.dflash.leave([row])  # a drafter window seeded from the dropped hit
            if counted:
                with row.apc.manager.lock:
                    row.apc.manager.stats.restored_tokens -= counted
            row.apc = None
            row.ckpts = []

    def _republishes(self) -> bool:
        """Joining the decode batch copies a row's prefill caches and drops them (the packed
        slot batch and the MTP head's slots): the row's own buffers are then free to keep."""
        return (
            self.layer.caps.slot_decode
            and self.batch.packed_slot_rows
            and (self.head is None or getattr(self.head, "republishes_slots", False))
        )

    def _restore_point(self, row: _Row, warm: list, prefix: int):
        """What a row that resumed a standing reply cache needs to store that state later
        without a copy: the recurrent states as restored (separate handles; the prefill
        replaces them, never writes them) and nothing of the K/V, whose rows below ``prefix``
        the prefill never writes. None when a checkpoint already holds that state (the idle
        store) or the layout is not plain K/V + recurrent state."""
        from mlx_vlm.models.cache import ArraysCache, KVCache

        from ..apc_manager import single_native_arrays_row

        if not self._republishes() or row.apc is None or not row.req.cache_store:
            return None
        manager = row.apc.manager
        holds = getattr(manager, "holds_exact", None)
        if holds is None or holds(_keys(row.req)[:prefix], row.salt):
            return None
        snaps: list = []
        for c in warm:
            if type(c) is KVCache and c.keys is not None and c.offset == prefix:
                snaps.append(None)
                continue
            snap = single_native_arrays_row(c) if type(c) is ArraysCache else None
            if snap is None:
                return None
            snaps.append(snap)
        return prefix, snaps

    def reference_supported(self) -> bool:
        """Whether this driver can take a reference checkpoint at all: its rows decode in their own caches (the finished row's buffers move
        at its end) or the decode batch republishes the prefill buffers it copies (the move happens at the join). A driver that decodes in
        slots without republishing (the 27B with its MTP head) copies its checkpoints, and a request must not be admitted as if it did not."""
        return self._republishes() or not self.layer.caps.slot_decode

    def reference_tip_supported(self) -> bool:
        """Whether a smaller conversation tip can carry next-turn room off the first-token path."""
        return self.reference_supported()

    def _reference_capture(
        self, row: _Row, end: int, *, restored: bool = False
    ) -> bool:
        """Take the final planned checkpoint of a long prompt as a reference checkpoint (see ``apc_reference``): True when it is
        taken (the caller stores nothing now), False for the ordinary copying capture.

        The prefill goes on to replace the recurrent states and the indexer's arrays and to write K/V rows from ``end`` on; the K/V
        rows below ``end`` are never written again, and the decode batch copies the row's prefill buffers at its join. So the
        small, replaced parts are captured here and the K/V buffers move into the checkpoint at the join."""
        from mlx_vlm.models.cache import KVCache

        from .. import apc_reference

        min_bytes = int(float(settings.get("YUNSHU_APC_REFERENCE_MIN_GB")) * (1 << 30))
        if (
            min_bytes <= 0
            or (row.reference_point is not None and row.reference_point[0] >= end)
            or row.restore_point is not None
            or row.apc is None
            or (not restored and end != max(row.ckpts, default=0))
        ):
            return False
        if self._republishes():
            mode = "join"  # the decode batch copies the row's prefill buffers at the join and drops them
        elif not self.layer.caps.slot_decode:
            mode = "end"  # the row decodes in its own caches: they are free when it finishes
        else:
            fallbacks.record(
                "apc_reference",
                "the layer decodes in slots but does not republish a row's prefill buffers: its checkpoints are copied",
            )
            return False
        caches = list(self.layer.apc_view(row.cache))
        if not caches or not apc_reference.all_ready(caches):
            fallbacks.record(
                "apc_reference",
                lambda: (
                    "cache types not ready for a reference snapshot: "
                    + ", ".join(
                        f"{name} ({info['reason']})"
                        for name, info in apc_reference.census(caches).items()
                        if not info["ready"]
                    )
                ),
            )
            return False
        if any(
            getattr(c, "split_view", None) is not None and c.split_view() is not None
            for c in caches
        ):
            # a row with rows still in its decode tail: taking its buffers as a reference would merge them first
            return False
        size = 0
        for c in caches:
            if isinstance(c, KVCache) and c.keys is not None and c.values is not None:
                size += int(
                    (c.keys.nbytes + c.values.nbytes) * end / max(1, c.keys.shape[-2])
                )
        padded = size * (end + REFERENCE_HEADROOM_TOKENS) // max(1, end)
        budget = getattr(row.apc.manager, "memory_max_bytes", None)
        if not apc_reference.wants_reference(size, padded, budget):
            return False
        if size < min_bytes and not _affordable_headroom(
            row, caches, list(row.mtp_cache or ()), end, REFERENCE_HEADROOM_TOKENS
        ):
            return False
        point = self._capture_point(row, end, caches)
        if point is None:
            return False
        captured, heads, targets = point
        row.reference_point = (end, captured, heads, targets, mode)
        engagement.count("apc_reference_capture")
        return True

    def _capture_point(self, row: _Row, end: int, caches: list):
        """``(captured, head clones, eval targets)`` of a reference point at ``end``, or None when a cache type has none."""
        from mlx_vlm.models.cache import ArraysCache, KVCache

        from ..apc_manager import single_native_arrays_row

        captured: list = []
        for c in caches:
            if type(c) is ArraysCache:
                snap = single_native_arrays_row(c)
                if snap is None:
                    return None
                captured.append(snap)
            elif isinstance(c, KVCache) and c.keys is not None and c.values is not None:
                captured.append(
                    {
                        name: getattr(c, name, None)
                        for name in (
                            "index_keys",
                            "index_position_ids",
                            "index_block_keys",
                            "index_block_ratio",
                        )
                    }
                )
            else:
                return None
        heads: list = []
        targets: list = []
        if row.mtp_cache is not None:
            from mlx_vlm.apc_adapters import clone_cache_entry

            for c in row.mtp_cache:
                h = clone_cache_entry(c, min_capacity_tokens=None, eval_targets=targets)
                if h is None:
                    return None
                heads.append(h)
        return captured, heads, targets

    def _keep_adopted_tip(self, row: _Row, prefix: int) -> None:
        """Capture, at the adopted length, what the prefill will replace (recurrent states, indexer arrays, head cells), so a
        row that ends unfinished can put the tip back. The K/V rows below ``prefix`` are never written again."""
        point = self._capture_point(row, prefix, list(self.layer.apc_view(row.cache)))
        if point is None:
            fallbacks.record(
                "apc_adopted_tip_unprotected",
                lambda: (
                    "the adopted layout has no reference snapshot: a cancelled turn loses the RAM tip"
                ),
            )
            return
        captured, heads, targets = point
        row.adopted_point = (prefix, captured, heads, targets, "end")
        if self._republishes():  # slot decode: the buffers are free at the join
            row.reference_point = (prefix, captured, heads, targets, "join")

    def _republish_reference(self, row: _Row, caches: list) -> None:
        """Store the checkpoint ``_reference_capture`` took, made of the row's prefill K/V buffers (``caches``: the decode batch has just
        copied them and dropped its references) and the captured states. The buffers move as they are and ``offset`` is the checkpoint's,
        as a restored entry has: the K/V rows from the checkpoint on are never read (every serialize path slices ``keys[..., :offset, :]``
        — upstream's exact branch, ``QSAKVCache.state``, ``detach_for_writer``'s spare-capacity slice — and a chunk file holds the stored
        rows only), so there is nothing to zero. Zeroing the tail here materialised the WHOLE K/V buffer at the eval below (the SPEC-58b
        class: production's 2.1-3.2 s release stalls at 220-643K-token prompts, decomposed in READY-64; the stored bytes are the same
        either way). OPTION A (SPEC-67): the end-mode reference's K/V is padded to
        logical + REFERENCE_HEADROOM_TOKENS, so the adoption guard (capacity >= the next
        prompt) passes for the conversation's own next turn — the decode commits trim the
        capacity to the logical length, which is why replay-b3's verdicts all read
        "capacity < prompt" and adoptions stayed 0."""
        point, row.reference_point = row.reference_point, None
        if point is None or row.apc is None:
            return
        from mlx_vlm.models.cache import ArraysCache, KVCache

        prefix, captured, heads, targets, _mode = point
        # Both publication points are past the first token: _finish_join runs on
        # the following step, or the row is leaving at reply end.
        headroom = REFERENCE_HEADROOM_TOKENS
        n = len(captured)
        if len(caches) < n:
            return
        holds = getattr(row.apc.manager, "holds_exact", None)
        if holds is not None and holds(_keys(row.req)[:prefix], row.salt):
            engagement.count(
                "apc_reference_already_held"
            )  # an entry of this very state exists: nothing to republish
            return
        headroom = _affordable_headroom(row, caches[:n], heads, prefix, headroom)
        out: list = []
        moved: list = []
        for c, cap in zip(caches[:n], captured, strict=True):
            if isinstance(cap, ArraysCache):
                out.append(cap)
                continue
            if not isinstance(c, KVCache) or c.keys is None or c.values is None:
                return
            kv = type(c)()
            kv.keys, kv.values, c.keys, c.values = c.keys, c.values, None, None
            if (
                getattr(c, "k_scales", None) is not None
            ):  # int8 rows: the codes mean nothing without their scales
                kv.k_scales, kv.v_scales, c.k_scales, c.v_scales = (
                    c.k_scales,
                    c.v_scales,
                    None,
                    None,
                )
            kv.offset = prefix
            for name, value in cap.items():
                if hasattr(kv, name):
                    setattr(kv, name, value)
            if headroom:
                if getattr(kv, "k_scales", None) is not None:
                    # int8 KV: codes + scales — padding the scales needs the group layout;
                    # the row publishes without headroom (today's shape) and the guard
                    # declines it, as before.
                    fallbacks.record(
                        "apc_reference_headroom_skipped",
                        lambda: "int8 KV: the reference publishes without headroom",
                    )
                else:
                    # a buffer that already carries headroom (an adopted tip put back) is not padded again
                    short = max(0, prefix + headroom - kv.keys.shape[-2])
                    if short:
                        kv.keys, kv.values, padded = _reference_room(
                            kv.keys, kv.values, short
                        )
                        if not padded:
                            headroom = 0
                    # one layer at a time: the old buffer is free before the next layer's padded one exists
                    mx.eval(kv.keys, kv.values)
            moved += [kv.keys, kv.values]
            moved += [
                a
                for a in (getattr(kv, "k_scales", None), getattr(kv, "v_scales", None))
                if a is not None
            ]
            out.append(kv)
        for head_cell in heads:
            # Heads are independent snapshots, so reserve their next-turn capacity too.
            # Quantized cells require scale padding and retain the conservative fallback.
            keys = getattr(head_cell, "keys", None)
            values = getattr(head_cell, "values", None)
            if headroom and keys is not None and values is not None:
                if getattr(head_cell, "k_scales", None) is None:
                    short = max(0, prefix + headroom - keys.shape[-2])
                    if short:
                        head_cell.keys, head_cell.values, padded = _reference_room(
                            keys, values, short
                        )
                        if not padded:
                            headroom = 0
                    moved.extend((head_cell.keys, head_cell.values))
            head_cell._yunshu_apc_head = True
        out += heads
        # The moved buffers stay evaluated (a lazy buffer parked in the RAM tier pins its whole
        # capture graph); on the evaluated arrays production's release sees this is a no-op.
        if moved or targets:
            # Timed in two parts: production stalled the MLX thread 2.3 s here at a row's end (12-21 07:53) while every probe measured
            # 33-69 ms, so a slow one must say which half (the moved K/V buffers or the MTP-head clones) and how much it moved.
            t_eval = time.perf_counter()
            mx.eval(*moved)
            t_moved = time.perf_counter()
            mx.eval(*targets)
            t_done = time.perf_counter()
            if t_done - t_eval > _REPUBLISH_EVAL_LOG_S:
                logger.warning(
                    "reference republish eval %.0f ms (moved K/V %.0f ms for %.2f GiB in %d arrays, MTP-head clones %.0f ms for %d arrays, "
                    "prefix=%d tokens, mode=%s)",
                    (t_done - t_eval) * 1000,
                    (t_moved - t_eval) * 1000,
                    sum(a.nbytes for a in moved) / 2**30,
                    len(moved),
                    (t_done - t_moved) * 1000,
                    len(targets),
                    prefix,
                    _mode,
                )
        try:
            ok = row.apc.defer_reference_checkpoint(
                _keys(row.req)[:prefix], out, extra_hash=row.salt
            )
            if ok:
                row.apc.flush_deferred_checkpoints()
        except Exception as exc:
            logger.warning("reference checkpoint failed", exc_info=True)
            fallbacks.record("reference_checkpoint_failed", lambda exc=exc: repr(exc))
            self.recovery.saw(exc)
            return
        logger.info(
            "round driver: reference checkpoint %s (%d tokens, %s)",
            "stored" if ok else "not stored",
            prefix,
            f"the row's own buffers + {headroom} tokens of next-turn headroom"
            if headroom
            else "the row's own buffers, no copy",
        )

    def _republish_restore(self, row: _Row, caches: list) -> None:
        """Store the state ``row`` resumed from, made of its own prefill buffers (``caches``,
        the K/V the decode batch just copied and released) and the recurrent snapshots taken
        at the restore: the buffers move into the checkpoint, their only holder (no copy), and
        ``offset`` is the restore point's. The K/V rows past it are never read (every serialize
        path slices ``keys[..., :offset, :]``, as in ``_republish_reference`` — READY-64), so
        there is nothing to zero; zeroing them here materialised the whole buffer at every
        standing resume's release (the SPEC-58b class)."""
        point, row.restore_point = row.restore_point, None
        if point is None or row.apc is None:
            return
        from mlx_vlm.models.cache import KVCache

        prefix, snaps = point
        if len(caches) != len(snaps):
            return
        out: list = []
        moved: list = []
        for c, snap in zip(caches, snaps, strict=True):
            if snap is not None:
                out.append(snap)
                continue
            if type(c) is not KVCache or c.keys is None or c.values is None:
                return
            kv = KVCache()
            kv.keys, kv.values, c.keys, c.values = c.keys, c.values, None, None
            moved += [kv.keys, kv.values]
            kv.offset = prefix
            out.append(kv)
        # The moved buffers stay evaluated (a lazy buffer parked in the RAM tier pins its whole
        # capture graph); on the evaluated arrays this is a no-op.
        if moved:
            mx.eval(*moved)
        try:
            ok = row.apc.republish_restore_point(
                _keys(row.req)[:prefix], out, extra_hash=row.salt
            )
        except Exception as exc:
            logger.warning("restore point republish failed", exc_info=True)
            fallbacks.record("restore_republish_failed", lambda exc=exc: repr(exc))
            self.recovery.saw(exc)
            return
        logger.info(
            "round driver: restore point of a standing resume %s (%d tokens, no copy)",
            "kept" if ok else "not kept",
            prefix,
        )

    def atom(self, pos: int) -> int:
        """Atom size of the prompt span that starts at ``pos``."""
        return self.long_chunk if pos >= self.long_from else self.chunk

    #: set on the background rows' driver: a prefill step takes about this long at most
    span_s: float | None = None
    #: prompt tokens a second of the last paced prefill step (before the first: a guess on the short side)
    _paced_rate = 2560.0

    @property
    def exact_cuts(self) -> bool:
        """Whether a prompt cut anywhere on the 64 grid gives the same bits: the split plan is installed and the
        layer declares it (``Feature.CUTS_CHANGE_NO_BIT``)."""
        return self.plan_split and self.layer.caps.exact_cuts

    def _paced_atom(self) -> int:
        """Exact cuts: the power of two of ``TAIL_ALIGN`` tokens that ``span_s`` seconds prefill, so a background
        row's cuts fall on the layer's own grid."""
        assert self.span_s is not None
        want, size = self._paced_rate * self.span_s, span.TAIL_ALIGN
        while size * 2 <= min(want, self.long_chunk):
            size *= 2
        return size

    def _prefill_plan(self, decoding: bool) -> tuple[int, Callable[[int], int]]:
        """One prefill step's token budget and atom. Background rows of a layer with exact cuts are paced; where the
        cuts decide the bits they read in the layer's own atoms, as interactive rows do (B-630: small steps there
        did not pass the quality gate, INCONCLUSIVE on Qwen4 at 256 tokens)."""
        budget = self._prefill_budget(decoding)
        if self.span_s is None or not self.exact_cuts:
            return budget, self.atom
        paced = self._paced_atom()

        def atom(pos: int) -> int:
            return min(self.atom(pos), paced)

        return min(budget, paced), atom

    def _prefill_budget(self, decoding: bool) -> int:
        """Tokens the planner may spend on one prefill span. While rows decode the span is capped
        at the default ``CHUNK``: a longer atom (Qwen4's 2048, the APC grid) ran as one ~460 ms
        forward and froze the streaming rows beside it (READY-65 Stage A), so a decode round must
        run between spans -- a small atom keeps a decoding row running beside a long prompt (the
        27B measurement behind ``_round_prefill_chunk``). Alone, ``idle_budget`` (never below one
        atom) is passed, so the cap never fires and an alone prefill plans exactly the spans it
        always did (SPEC-65; the engagement counter is ``prefill_span_bounded``)."""
        return min(self.chunk, CHUNK) if decoding else self.idle_budget

    def window_salt(self, salt: int) -> tuple[int, str]:
        """(key salt, target name) of a row's drafter windows, from its cache ``salt``."""
        from yunshu_engine.blocks import window_store as win

        mixed = win.target_salt(self.lm, self.dflash.capture_ids, salt)
        return mixed, self.lm._yunshu_window_target

    def _window_key(self, salt: int, ids) -> tuple:
        from yunshu_engine.blocks import window_store as win

        mixed, target = self.window_salt(salt)
        return win.key_for(mixed, ids, target)

    def _store_window(self, row: _Row, end: int) -> None:
        if self.dflash is None or not self.dflash.can_draft:
            return
        try:
            from yunshu_engine.blocks import window_store as win

            layers = self.dflash.window(row)
            if layers is None:
                return
            key = self._window_key(row.salt, _prefix(_keys(row.req), end))
            row.window_keys.add(key)
            win.put(
                key,
                layers,
                sum(int(x.nbytes) for x in layers),
            )
        except (
            Exception
        ) as exc:  # an optimisation only: a miss leaves the suffix-only context
            logger.debug("drafter window store failed", exc_info=True)
            fallbacks.record("drafter_window_store_failed", lambda exc=exc: repr(exc))

    def _seed_window(self, row: _Row) -> None:
        if self.dflash is None or not self.dflash.can_draft or row.hit <= 0:
            return
        from yunshu_engine.blocks import window_store as win

        key = self._window_key(row.salt, _prefix(_keys(row.req), row.hit))
        row.window_keys.add(key)
        layers = win.get(key)
        if layers is None:
            return
        self.dflash.seed(row, layers)
        logger.info(
            "Round driver: DFlash drafter window restored from APC hit: %d positions"
            " (prefix %d)",
            int(layers[0].shape[1]),
            row.hit,
        )

    @staticmethod
    def _store_dropped(reason: str, it: Item) -> None:
        """A planned APC checkpoint that was not stored for a reason that is not a plan decision (X-Yunshu-Cache-Store off, no
        cache for the row and the APC's own declines are not drops): ``apc_store_dropped_<reason>`` in
        /v1/yunshu/status ``optimizations`` and one debug line."""
        engagement.count(f"apc_store_dropped_{reason}")
        logger.debug("APC checkpoint at %d dropped: %s", it.end, reason)

    def _store_checkpoint(
        self,
        row: _Row,
        end: int,
        snap: tuple[list, list] | None = None,
        *,
        final: list | None = None,
    ) -> None:
        """Store the APC checkpoint at ``end``: from the row's cache, or from ``snap`` = (per-layer clones, their
        arrays) taken while a layer-major prefill passed ``end`` (the row's cache has moved on by then)."""
        if (
            getattr(row, "quarantined", False)
            or not row.req.cache_store
            or row.apc is None
        ):
            return  # X-Yunshu-Cache-Store: off, or no cache for this row (its checkpoints are plan cuts only): the plan and lookup stay an ordinary request's
        self._store_window(row, end)
        assert row.cache is not None
        declines = getattr(row.apc, "store_declines", None)
        if declines is not None and declines(end):
            # a stride boundary outside the plan: refused before the ids are sliced, tupled and hashed
            if snap is not None:
                expert_stream.LAYER_MAJOR["declined"] += 1
            return
        if snap is None and final is None and self._reference_capture(row, end):
            return
        reference_only_final = (
            snap is None
            and final is None
            and getattr(row.req, "reference_only", False)
            and end == max(row.ckpts, default=0)
        )
        # SPEC-66 (lead 04:4x): this used to DROP the final checkpoint of a reference_only
        # request here ("no reference snapshot and no room for a copy") — the admission that
        # marked the request declined the room for the copy. The tip is the single most
        # valuable checkpoint: the conversation's next turn needs it. Fall through to the
        # ordinary store instead — the manager's eviction takes older UNPROTECTED entries
        # first (the fresh-tip guard) and write-behinds them to SSD, which is what keeps the
        # memory protection intact. Only when the store itself refuses is the checkpoint
        # dropped, and that is logged. No reservation at admission: that taxes every request
        # for the rare case.
        if (
            final is not None
        ):  # the target and head entries as they were at ``end`` (``_inline_caches``)
            caches = list(final)
        else:
            caches = (
                list(self.layer.apc_view(row.cache)) if snap is None else list(snap[0])
            )
            if row.mtp_cache is not None:
                caches += row.mtp_cache
        apc = row.apc
        if snap is not None:
            # stored at once (not deferred): the deferred flush drops a checkpoint near the prompt's end as superseded
            # by the final one, which the span-by-span path stores at its step; and a step's snapshots must not pile up
            try:
                stored = apc.store_checkpoint(
                    _keys(row.req)[:end], caches, extra_hash=row.salt
                )
                if not stored:  # APC stores only its own plan's points: a decline is as normal as in the step-ending path
                    expert_stream.LAYER_MAJOR["declined"] += 1
            except Exception as exc:
                expert_stream.LAYER_MAJOR["skipped"] += 1
                engagement.count("apc_store_dropped_store_failed")
                logger.warning("APC checkpoint store failed", exc_info=True)
                fallbacks.record("apc_store_failed", lambda exc=exc: repr(exc))
                self.recovery.saw(exc)
            return
        # A row captures its checkpoint as lazy detached arrays and the copy is evaluated by
        # flush_checkpoints after ITS first token is out -- per row (SPEC-65b Q2). The old
        # all-rows gate (flush only when every row has emitted) stayed closed while a newcomer
        # prefilled for minutes, so a capture could not defer beside another row and the copy
        # was paid synchronously on the driver thread between spans (the 1107 ms store;
        # production 00:23's row-end store 3438 ms). Deferring for every row and flushing per
        # row keeps the pin window the lone-row protocol always had: capture -> that row's own
        # first token, never the whole batch's.
        defer = hasattr(apc, "flush_deferred_checkpoints")
        # The row's own caches lead the checkpoint and are never trimmed during decode, so their
        # K/V may be aliased instead of copied (_alias_or_clone). The MTP head caches the driver
        # appends after them ARE trimmed during decode and stay on the copying path. Exact for both
        # the live and the inline (pre-cloned) cache list.
        alias_leading = len(caches) - len(row.mtp_cache or ())
        # Only Yunshu's _Coordinator aliases the leading K/V: its store_checkpoint takes
        # alias_leading. The stock upstream coordinator _new_coordinator falls back to for a stock
        # manager does not and would refuse the whole call -- ask the callee and cache the answer
        # on it (a slots class cannot hold the marker: recompute next time).
        takes_alias = getattr(apc, "_takes_alias_leading", None)
        if takes_alias is None:
            import inspect

            takes_alias = (
                "alias_leading" in inspect.signature(apc.store_checkpoint).parameters
            )
            with contextlib.suppress(Exception):
                apc._takes_alias_leading = takes_alias
        t_store = time.perf_counter()
        try:
            if defer:
                apc.defer_checkpoint_stores = True
            stored = apc.store_checkpoint(
                _keys(row.req)[:end],
                caches,
                extra_hash=row.salt,
                **({"alias_leading": alias_leading} if takes_alias else {}),
            )
            if reference_only_final and not stored:
                # the one remaining drop: the store refused even with the older unprotected
                # entries evictable first (SPEC-66) — log it, the tip is gone for this turn
                engagement.count("apc_store_dropped_reference_unavailable")
                logger.info(
                    "APC checkpoint at %d dropped: no reference snapshot and the store "
                    "refused even with the older unprotected entries evictable first",
                    end,
                )
            if end >= 32768:
                logger.info(
                    "APC checkpoint store at %d tokens: %.0f ms on the driver thread (deferred=%s, other rows %d)",
                    end,
                    (time.perf_counter() - t_store) * 1000,
                    defer,
                    len(self.rows) - 1,
                )
            if defer and apc not in self._deferred_apcs:
                self._deferred_apcs.append(apc)
        except Exception as exc:
            engagement.count("apc_store_dropped_store_failed")
            fallbacks.record("apc_store_failed", lambda exc=exc: repr(exc))
            self.recovery.saw(exc)
            logger.warning("APC checkpoint store failed", exc_info=True)
        finally:
            if defer:
                apc.defer_checkpoint_stores = False

    def _inline_caches(self, row: _Row, at: int) -> list | None:
        """The row's caches as they were at the prompt position ``at``, after a prefill that ran past it in one span: K/V-type
        entries are copies trimmed to ``at`` (their rows are a prefix of the final ones), sequence-state entries (``ArraysCache``)
        take the slots the layers recorded passing ``at`` (``span.rewind_scope``). None when any entry cannot be rewound: a
        partial checkpoint is never stored."""
        from mlx_vlm.apc_adapters import clone_cache_entry

        assert row.cache is not None
        n = len(row.req.ids)
        drop = n - at
        targets: list = []
        out: list = []
        entries = list(self.layer.apc_view(row.cache)) + list(row.mtp_cache or [])
        for entry in entries:
            captured = span.take_rewind(entry)
            copy = clone_cache_entry(
                entry, min_capacity_tokens=None, eval_targets=targets
            )
            if copy is None:
                return None
            slots = getattr(copy, "cache", None)
            if isinstance(slots, list) and getattr(entry, "keys", None) is None:
                for i, value in enumerate(slots):
                    if value is None:
                        continue
                    if i not in captured:
                        return None
                    slots[i] = captured[i]
            else:
                trim = getattr(copy, "trim", None)
                if (
                    not callable(trim)
                    or int(getattr(copy, "offset", -1)) != n
                    or trim(drop) != drop
                ):
                    return None
            out.append(copy)
        return out

    def _store_inline(self, it: Item) -> None:
        """The checkpoint at ``row.inline_at`` of a prompt that just finished its one final span (the tail pass is not run)."""
        row = it.row
        at = row.inline_at
        if row.cache is None or row.apc is None or not row.req.cache_store:
            for entry in row.cache or []:  # nothing was asked of the layers
                span.take_rewind(entry)
            return
        caches = self._inline_caches(row, at)
        if caches is None:
            engagement.count("apc_inline_checkpoint_refused")
            self._store_dropped("inline_missing", it)
            return
        engagement.count("apc_inline_checkpoint")
        self._store_checkpoint(row, at, final=caches)

    def planned_checkpoints(self, handle: Any) -> tuple[int, list[int]] | None:
        """``(apc salt, checkpoint lengths this row's prefill will store)`` of the row owned by
        ``handle``, or None (the runner's prefix single-flight waits for them)."""
        for r in self.rows:
            if r.req.handle is handle and r.apc is not None:
                return r.salt, list(r.ckpts)
        return None

    def reference_pending(self, handle: Any, n: int) -> str | None:
        """``"join"`` while the row of ``handle`` holds the reference checkpoint at ``n`` it will publish when it joins
        the decode batch, ``"end"`` when at the end of its reply, else None."""
        for r in self.rows:
            if r.req.handle is handle:
                point = r.reference_point
                return point[4] if point is not None and point[0] == n else None
        return None

    def late_publication(self, handle: Any, n: int) -> str | None:
        """``reference_pending`` for a row that has not captured ``n`` yet: what ``_reference_capture`` will do with
        its final planned checkpoint, from the K/V size it is heading for."""
        for r in self.rows:
            if r.req.handle is not handle:
                continue
            if r.reference_point is not None and r.reference_point[0] == n:
                return cast("str | None", r.reference_point[4])
            if n == r.inline_at:
                return None  # stored the ordinary way, at the first token
            min_gb = float(settings.get("YUNSHU_APC_REFERENCE_MIN_GB"))
            if r.apc is None or min_gb <= 0 or n != max(r.ckpts, default=0):
                return None
            size = 0.0
            for c in self.layer.apc_view(r.cache) if r.cache is not None else []:
                keys, values = getattr(c, "keys", None), getattr(c, "values", None)
                if isinstance(keys, mx.array) and isinstance(values, mx.array):
                    size += (keys.nbytes + values.nbytes) * n / max(1, keys.shape[-2])
            from ..apc_reference import wants_reference

            padded = int(size * (n + REFERENCE_HEADROOM_TOKENS) / max(1, n))
            budget = getattr(r.apc.manager, "memory_max_bytes", None)
            if not wants_reference(
                int(size), padded, budget, tip=self.reference_tip_supported()
            ):
                return None
            if self._republishes():
                return "join"
            return None if self.layer.caps.slot_decode else "end"
        return None

    def flush_checkpoints(self, apcs: list | None = None) -> None:
        """Evaluate and publish the captured checkpoints (after the tokens were emitted).
        ``apcs``: only those coordinators -- the per-row flush point (SPEC-65b Q2). None: all of
        them (a lookup must see what earlier requests captured; a preempted row's captures are
        published before the rows leave; the runner's single-job protocol)."""
        if apcs is None:
            pending, self._deferred_apcs = self._deferred_apcs, []
        else:
            pending = [a for a in self._deferred_apcs if any(a is x for x in apcs)]
            self._deferred_apcs = [
                a for a in self._deferred_apcs if not any(a is x for x in apcs)
            ]
        t0 = time.perf_counter()
        try:
            self._flush_pending(pending)
        finally:
            if pending:
                logger.info(
                    "round driver: deferred checkpoints flushed in %.1f ms (%d apc), "
                    "active %.0f MiB cache %.0f MiB peak %.0f MiB, wall %.3f",
                    (time.perf_counter() - t0) * 1e3,
                    len(pending),
                    mx.get_active_memory() / 2**20,
                    mx.get_cache_memory() / 2**20,
                    mx.get_peak_memory() / 2**20,
                    time.time() % 1000,
                )

    def _flush_pending(self, pending: list) -> None:
        failure: Exception | None = None
        for apc in pending:
            try:
                apc.flush_deferred_checkpoints()
            except Exception as exc:
                logger.warning("APC deferred checkpoint flush failed", exc_info=True)
                fallbacks.record("apc_flush_failed", lambda exc=exc: repr(exc))
                if failure is None or not command_failed(failure):
                    failure = exc
        if failure is not None:
            self.recovery.saw(failure)

    def remove(self, handle: Any, *, failed: bool = False) -> None:
        """Take a row out of the batch. ``failed``: its step raised, so its buffers are not trustworthy (the failed
        command may have been the copy of them): nothing of it is stored, and an adopted tip is dropped."""
        gone = [r for r in self.rows if r.req.handle is handle]
        gone += self.recovery.drop(handle)
        if self.recovery.late is not None and command_failed(self.recovery.late):
            failed = True  # known since the last step: its buffers may be part of it
        if failed:
            for r in gone:
                r.reference_point = r.adopted_point = r.restore_point = None
                if r.apc is not None:
                    r.apc.discard_deferred_checkpoints()
                    if r.apc in self._deferred_apcs:
                        self._deferred_apcs.remove(r.apc)
                r.cache = r.mtp_cache = None
                # a row that emitted its last token in the failed step must not reach the decode-tail store, which cuts its
                # cache back out of the shared slots
                r.finished = False
        self._drop_ahead(gone)
        # A cancelled prefill commits what its completed spans forwarded (upstream mlx-serve
        # 385c3957/218c7664, SPEC-46 L075): the row's deferred captures are flushed — the same
        # evaluate-and-publish machinery the step end uses, exception-guarded per apc — BEFORE
        # the release frees their cache state, so a retry of the prompt resumes from the last
        # forwarded boundary instead of re-prefilling. Whatever fails (or nothing) is then
        # dropped, exactly as before.
        pending = [
            apc
            for r in gone
            if (apc := getattr(r, "apc", None)) is not None
            and apc in self._deferred_apcs
        ]
        if pending:
            self._flush_pending(pending)
            for apc in pending:
                apc.discard_deferred_checkpoints()
                self._deferred_apcs.remove(apc)
        self.rows = [r for r in self.rows if r.req.handle is not handle]
        self.recovery.forget_late()
        # a row cancelled after its first token but before it joined the decode batch must not stay queued to join it
        self._pending_join = [
            r for r in self._pending_join if r.req.handle is not handle
        ]
        self._release(gone)
        if self.dflash is not None:
            self.dflash.leave(gone)

    def moving_bytes(self, handle: Any) -> int:
        """The memory :meth:`hand_over` needs for this row beside what it holds."""
        return sum(
            int(self.batch.moving_bytes(r)) for r in self.rows if r.req.handle is handle
        )

    def settle(self) -> list[Event]:
        """Between two steps: read out what is queued on the device, so that a row may leave or come. Hand the tokens out before
        anything else is done with the rows. A failure in it is a failed step."""

        def work() -> list[Event]:
            events = (
                self._settle_ahead()
                if any(r.ahead is not None for r in self.rows)
                else []
            )
            self._finish_join()
            return events

        return self._guarded(work)

    def hand_over(self, handle: Any, to: RoundDriver) -> bool:
        """A row goes on in ``to``, another driver of the same model, exactly where it is: in its prompt or in its reply. Both
        drivers have been settled. False: not now, a failure noted meanwhile comes first. A move that fails leaves the row
        paused in ``to``, without device state (one that cannot start again is gone), and raises."""
        if self.recovery.move(handle, to.recovery):
            return True
        row = next(r for r in self.rows if r.req.handle is handle)
        if row.apc is not None:
            self.flush_checkpoints([row.apc])
        if self.recovery.late is not None or to.recovery.late is not None:
            return False
        try:
            with self._writing(), to._writing():
                if row.hslot is not None and self.head is not None:
                    self.head.hand_over(row, to.head)
                    if row.hslot is None:
                        # the head lagged behind the reply: the row goes on without drafts
                        row.drafting, row.draft_dev, row.nd = False, None, 0
                        fallbacks.record(
                            "hand_over_without_head", "head state incomplete"
                        )
                self.batch.hand_over(row, to.batch)
                self._part_with(row, to)
                mx.eval(*to.live_kv_arrays())
        except Exception:
            for driver in (self, to):
                driver._drop_state(row)
            if not to.recovery.take_in(row):
                to._release([row])
            raise
        engagement.count("row_hand_over")
        return True

    def _part_with(self, row: _Row, to: RoundDriver) -> None:
        if self.copy_rows is not None:
            self.copy_rows.drop([row])  # read anew from the row's own tokens
        self.rows = [r for r in self.rows if r is not row]
        to.rows.append(row)
        if (lazy := self._lazy_ids.pop(id(row), None)) is not None:
            to._lazy_ids[id(row)] = lazy
        if self.recovery.trying is row:
            self.recovery.trying = None

    def _drop_state(self, row: _Row) -> None:
        """Everything this driver keeps for ``row``, wherever a move that failed has left it."""
        self.rows = [r for r in self.rows if r is not row]
        self._lazy_ids.pop(id(row), None)
        if any(r is row for r in self.batch.rows):
            self.batch.leave([row])
        if self.head is not None and any(r is row for r in self.head.rows):
            self.head.leave([row])
        if self.dflash is not None:
            self.dflash.leave([row])
        if self.copy_rows is not None:
            self.copy_rows.drop([row])
        if self.recovery.trying is row:
            self.recovery.trying = None
        self._clean_empty_set()

    def _release(self, gone: list[_Row]) -> None:
        """Drop rows' slots in the decode batch and the head's."""
        if gone:
            # a paused row may go on in the place of each that held one
            self.recovery.room += sum(not getattr(r, "paused", False) for r in gone)
            from .. import gpu_window

            gpu_window.boundary("request_end")
        if gone:
            engagement.request_end(
                mtp=self.head is not None and any(r.generated for r in gone),
                tokens=max((r.generated for r in gone), default=0),
                batch=self.batch,
            )
        if gone and self.head is not None and any(r.generated for r in gone):
            # what the draft-depth allocator believed when this reply ended: per-width step cost,
            # per-depth chain cost and the rows' acceptance (compare with the measured tok/s)
            logger.info(
                "Round driver draft cost: chain %.2f ms/depth, steps %s, rates %s",
                self.chain_ms,
                {
                    f"{n}:{m or '-'}": {
                        k: round(v, 1) for k, v in sorted(c.points.items())
                    }
                    for (n, m), c in sorted(
                        self._costs.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")
                    )
                },
                [round(x, 2) for x in gone[0].rates[: self.max_draft]],
            )
        for r in gone:
            # keyed by ``id(row)``: a later row may get the same id
            self._lazy_ids.pop(id(r), None)
            self._pending_heads.pop(id(r), None)
        for r in gone:
            bank = getattr(r, "adapter_bank", None)
            if bank is not None:
                bank.release_adapter(r.req.adapter)
                r.adapter_bank = None
            ng = getattr(r, "ngram", None)
            if ng is not None and ng.windows:
                logger.info(
                    "Round driver %s row: %d windows, %d drafted, %d accepted, %d tokens (%s) step ms %s",
                    ng.name,
                    ng.windows,
                    ng.drafted,
                    ng.landed,
                    r.generated,
                    ng.depth_report(),
                    ng.cost_report(),
                )
        for r in gone:
            if getattr(r, "quarantined", False):
                r.adopted_point = r.reference_point = r.restore_point = None
                r.cache = r.head_cache = r.mtp_cache = None
                continue
            if getattr(r, "adopted_point", None) is not None:
                if (r.faulted or not r.finished) and r.cache:
                    # cancelled or failed: the tip this row took over goes back at its own length
                    longer = getattr(r, "reference_point", None)
                    if not (r.finished and longer and longer[0] > r.adopted_point[0]):
                        r.reference_point = (
                            r.adopted_point
                        )  # no longer checkpoint to keep
                    r.adopted_point = None
                    try:  # putting a tip back must never stop the release of the row's slots
                        self._republish_reference(r, list(r.cache))
                    except Exception as exc:
                        logger.warning(
                            "APC: the adopted tip could not be put back", exc_info=True
                        )
                        fallbacks.record("apc_adopted_tip_unprotected", repr(exc))
                        self.recovery.saw(exc)
                    r.cache = r.reference_point = None
                    continue
                r.adopted_point = None
            if getattr(r, "reference_point", None) is not None:
                # the row has finished and its own buffers are still its own ("end": it decoded in them; "join": it left before
                # it joined, at its first token): they move into the checkpoint (the reply cache is not stored for this row: it
                # would hold the same buffers a second time). A grammar dead end too: the checkpoint is the prompt alone.
                if r.finished and r.cache:
                    try:  # a checkpoint that cannot be stored must not fail the other rows' step
                        self._republish_reference(r, list(r.cache))
                    except Exception as exc:
                        logger.warning(
                            "APC: the reference checkpoint could not be stored",
                            exc_info=True,
                        )
                        fallbacks.record("apc_reference_unstored", repr(exc))
                        self.recovery.saw(exc)
                    r.cache = r.reference_point = None
                else:
                    r.reference_point = None
        alone = len(gone) == 1 and not self.rows
        for r in gone:
            if r.finished and not r.faulted and self.finish_hook is not None:
                if self._store_reply(r, alone):
                    break  # the device failed: nothing more is copied out of this step
        if alone and gone[0].cache and not getattr(gone[0], "quarantined", False):
            # The last row leaves with its own K/V buffers that no store took: pool them for the next request's
            # cache hit, as the runner's _finish does (restore writes into a pooled buffer instead of allocating
            # a context-sized one).
            from ..kernels import buffer_cache

            buffer_cache.offer_restore_buffers(gone[0].cache)
        if any(r.slot is not None for r in gone):
            self.batch.leave([r for r in gone if r.slot is not None])
        if self.head is not None and any(r.hslot is not None for r in gone):
            self.head.leave([r for r in gone if r.hslot is not None])
        if self.copy_rows is not None:
            self.copy_rows.drop(gone)
        self._clean_empty_set()

    def _reply_bytes(self, row: _Row) -> int:
        """Bytes a copy of the row's K/V takes: its share of the shared slots, or its own buffers."""
        slots = getattr(self.batch, "slots", None)
        if row.slot is not None and slots is not None and row.cache is None:
            return int(slots.slot_bytes() * row.n // max(1, slots.cap))
        return sum(int(a.nbytes) for a in cache_buffers(row.cache or []))

    def _store_reply(self, row: _Row, alone: bool) -> bool:
        """Hand a finished row's K/V to the runner's reply store (``finish_hook``), beside rows that go on decoding
        too: without it their next turn resumes from the last prompt checkpoint. A row in shared slots has its own
        caches (and its head's) copied out first; beside other rows that copy is made only for a reply the store
        takes and that the memory gate has room for (``reply_room``). True: the device refused, nothing more is copied."""
        wanted = (
            row.apc is not None
            and row.req.use_apc
            and row.req.cache_store
            and len(row.context) > len(row.req.ids)
        )
        # a state no key can vouch for is never stored: a window that could not be undone. The rows of a failed step do not
        # come here with a cache (``recovery.py``)
        # nor of one whose next step could not be queued
        if row.broken or self.recovery.late is not None:
            return False
        if not alone and not (
            wanted
            and (
                self.reply_room is None or self.reply_room(row, self._reply_bytes(row))
            )
        ):
            return False
        # rows in shared slots (the packed set, whatever its prefill returns) give their K/V back as a copy; the
        # generic layer's rows keep their own caches (``per_token_rows``, no slots to cut)
        packed = self.layer.caps.slot_decode and self.batch.packed_slot_rows
        if (
            row.apc is not None
            and row.slot is not None
            and ((packed and wanted) or not self.layer.caps.per_token_rows)
        ):
            try:
                self.batch.cut_out(row)
                if (
                    packed
                    and wanted
                    and self.head is not None
                    and row.drafting
                    and row.hslot is not None
                ):
                    row.head_cache = self.head.restore(row)
            except Exception as exc:
                logger.warning("decode cache cut-out failed", exc_info=True)
                fallbacks.record("decode_cutout_failed", lambda exc=exc: repr(exc))
                row.cache = None
                self.recovery.saw(exc)
                if device_failure(exc):
                    return True
        if not row.cache:
            return False
        if self.dflash is not None:
            self.dflash.finish_tail(row)
        try:
            held = bool(self.finish_hook(row))
        except Exception as exc:
            logger.warning("decode cache store failed", exc_info=True)
            fallbacks.record("decode_store_failed", lambda exc=exc: repr(exc))
            self.recovery.saw(exc)
            return device_failure(exc)
        if held:
            if not alone:
                engagement.count("reply_cache_beside_rows")
            row.cache = None  # the store owns the buffers now
        return False

    def busy(self) -> bool:
        live = self.__dict__.get("duplex")
        return bool(
            self.rows or self.recovery.paused or (live is not None and live.ready)
        )

    def live_kv_arrays(self) -> list:
        """The device arrays the rows hold right now, each once: the decode batch's own (slot buffers, GDN / conv state, drafter
        rings), the head's slots, and the single-row caches of rows still prefilling. Array metadata only, no evaluation."""
        arrays = list(self.batch.arrays())
        head_slots = getattr(self.head, "slots", None)
        if head_slots is not None:
            arrays += head_slots.arrays()
        for r in list(self.rows):
            for cache in (r.cache, r.mtp_cache):
                if cache:
                    arrays += cache_buffers(cache)
        seen: set[int] = set()
        return [a for a in arrays if not (id(a) in seen or seen.add(id(a)))]  # type: ignore[func-returns-value]  # set.add returns None: falsy, so the first sight of each id is kept

    def live_kv_bytes(self) -> tuple[int, int] | None:
        """``(held, idle)`` bytes of the KV and recurrent state the rows hold right now (``live_kv_arrays``); ``idle`` is the
        part of ``held`` that sits in free slots no row has. Computed on read, no hot-path counter; None when the lists changed
        under the read (a concurrent MLX-thread step), the caller reports unknown."""
        try:
            held = sum(int(a.nbytes) for a in self.live_kv_arrays())
            idle = sum(
                int(s.idle_bytes())
                for s in (
                    getattr(self.batch, "slots", None),
                    getattr(self.head, "slots", None),
                )
                if s is not None
            )
        except (RuntimeError, IndexError, KeyError, AttributeError):
            return None
        return held, idle

    # ── sampling ─────────────────────────────────────────────────────────
    def _processed(
        self, row: _Row, lg: mx.array, first: bool, feed: mx.array | None = None
    ) -> mx.array:
        """The request's processors over one row. ``feed``: the row's token still in flight on the device (a draw queued ahead,
        ``_queue_ahead``); the committed context does not hold it yet, so a processor that counts the fed token takes it from here."""
        for p in row.req.processors:
            if not first and hasattr(p, "process_last_token"):
                lg = p.process_last_token(row.context[-1] if feed is None else feed, lg)
            elif not first and hasattr(p, "follow_context"):
                lg = p.follow_context(row.context, lg)
            elif _mlx_closure(p):
                # mlx-lm's closures read at most the last PENALTY_CONTEXT tokens (``windowable``)
                lg = p(mx.array(row.context[-PENALTY_CONTEXT:]), lg)
            elif getattr(p, "context_free", False):
                lg = p(
                    mx.array([], dtype=mx.int32), lg
                )  # reads no history: no per-token array of the context
            else:
                lg = p(mx.array(row.context), lg)
        return lg

    def _sample(self, row: _Row, logprobs: mx.array, ahead: int = 0) -> mx.array:
        p = row.req.sampling
        if p is None:
            return mx.argmax(logprobs, axis=-1)
        if row.base is not None:
            # row.generated is this draw's generation index: draws happen one per committed token
            return keyed_sampling.sample_rows(
                logprobs,
                p,
                mx.array(np.array([row.base], dtype=np.uint64)),
                mx.array([row.generated + ahead]),
            )
        if row.miro is not None:
            # mirostat replaces the truncating filters (llama.cpp): only the temperature scaling reaches it
            from ..sampler_extras import mirostat_draw

            row.miro_was = copy.deepcopy(row.miro)
            return mirostat_draw(row.miro, logprobs * (1 / p.temperature))
        x = keyed_sampling.filter_logprobs(logprobs, p)
        if row.key is not None:
            row.key, sub = mx.random.split(row.key)
            row.key_draws += 1
            return mx.random.categorical(x, key=sub)
        return mx.random.categorical(x)

    def _draw(
        self,
        items: list[Item],
        hidden: mx.array | None,
        target_logits=None,
        ahead: int = 0,
        feeds: dict[int, mx.array] | None = None,
    ):
        """Logits at every decode window position and the last position of a
        prompt finished this step; the row's token(s) at each. Returns
        ``[(item, token ids array, logprob arrays or None)]``. ``ahead`` is how many tokens
        of the row are still in flight (not yet committed to ``row.generated``): a draw queued
        ahead (``_queue_ahead``) is the row's generation index ``generated + ahead``, so a keyed
        draw is the one the serial step would make."""
        pick: list[int] = []
        outs = []
        for it in items:
            if it.kind == "d":
                outs.append((it, len(pick), it.count))
                pick.extend(range(it.at, it.at + it.count))
            elif it.end == len(it.row.req.ids):
                outs.append((it, len(pick), 1))
                pick.append(it.at + it.count - 1)
        if not pick:
            return []
        indices = mx.array(pick, dtype=mx.int32)
        assert (
            hidden is not None or target_logits is not None
        )  # a picked row has a hidden row
        lg = (
            self._logits(cast(mx.array, hidden)[indices])
            if target_logits is None
            else target_logits[indices]
        )
        model_lg = lg  # before masks/processors introduce legitimate -inf bans
        # Serial greedy decoding samples ``logits - logsumexp(logits)`` in the logits
        # dtype, so its argmax runs over rounded log-probabilities: two adjacent bf16
        # logits can land on one value and the tie goes to the lower id. Take the same
        # argmax so a verified row picks the token serial decode would (omlx 26375259).
        # the argmax of ``lg`` is computed on first use: None while ``lg`` changes below
        greedy_norm: mx.array | None = None
        # (the row's normalizer, its logits are the model's own; None: its tokens are checked already)
        checks: list[tuple[list[mx.array], bool | None]] = []
        greedy: mx.array | None = None
        greedy_ok: mx.array | None = (
            None  # ``greedy`` with the marker of an invalid row
        )
        draws: list[tuple[Item, Any, Any]] = []
        for it, off, n in outs:
            row = it.row
            normalizers: list[mx.array] = []
            checks.append(
                (normalizers, not row.req.processors and row.req.guide is None)
            )
            if row.replay:
                # its tokens are known, and its grammar and processors are past them
                draws.append((it, mx.array(row.replay[:n], dtype=mx.int32), None))
                continue
            req = row.req
            host = None  # the window's tokens (root first) on the host, when a row needs them
            if it.kind == "d" and (row.generic or req.guide is not None):
                host = (
                    [row.pending]
                    if it.tokens is None
                    else [int(t) for t in it.tokens.reshape(-1).tolist()]
                )
            if req.guide is not None:
                from ..tool_call_grammar import apply_bitmask

                # a window's position j is masked by the guide state after its path: ``plan``
                try:
                    mask = (
                        req.guide.plan(host[1:], n)
                        if host is not None and n > 1
                        else req.guide.mask()
                    )
                except GrammarDeadEndError as exc:
                    # this row's grammar has no continuation: record it on the guide (the runner fails
                    # this one request: ``_row_fault``) and keep the step going for the other rows
                    req.guide.fault = exc
                    mask = None
                except Exception as exc:  # noqa: BLE001 - one row's constraint, not the step's
                    _row_broke(row, exc)
                    mask = None
                if mask is not None:
                    # This row's slice only; other packed distributions stay intact.
                    masked = apply_bitmask(lg[off : off + n], mask)
                    lg = mx.concatenate([lg[:off], masked, lg[off + n :]], axis=0)
                    greedy = None
            if row.generic:
                # the request's processors on every window row, in list order, after the guide's
                # mask (a mask is -inf: the order only matters to top-n-sigma, and the plain row
                # and the window take the same one)
                try:
                    masked = window_processed(
                        req.processors,
                        lg[off : off + n],
                        row.context,
                        row.generated + ahead,  # a draw queued ahead is that much later
                        host,
                        None,
                    )
                except Exception as exc:  # noqa: BLE001 - the request's own processor
                    _row_broke(row, exc)
                    masked = lg[off : off + n]
                lg = mx.concatenate([lg[:off], masked, lg[off + n :]], axis=0)
                greedy = None
            # A row is processed either by the device branches here or one row at a time by ``_processed``
            # below, never both: a ban survives a second application, a logit bias does not.
            serial = (
                bool(req.processors)
                and not row.generic
                and row.keyed is None
                and not (
                    req.sampling is None
                    and not req.logprobs
                    and (row.penalty is not None or static_mask_only(req.processors))
                )
            )
            if (
                req.processors
                and not row.generic
                and not serial
                and (row.penalty is not None or static_mask_only(req.processors))
            ):
                # static bans and biases (alone or beside the one penalty below): every window row gets
                # the mask a plain row applies (``pure_at``), so a drafting row verifies against the same
                # distributions; the penalty row draws by argmax or the keyed sampler, never ``_processed``
                try:
                    masked = static_rows(
                        req.processors,
                        row.penalty,
                        row.generated + ahead,
                        lg[off : off + n],
                    )
                except Exception as exc:  # noqa: BLE001 - the request's own processor
                    _row_broke(row, exc)
                    masked = lg[off : off + n]
                lg = mx.concatenate([lg[:off], masked, lg[off + n :]], axis=0)
                greedy = None
            if (
                row.penalty is not None
                and not row.generic
                and not serial
                and it.kind == "d"
            ):
                # a drafting row's penalty: every window row over the tokens fed up to it (a prompt's
                # last position has nothing generated yet, as the serial first call)
                feed = feeds.get(id(row)) if feeds else None
                if feed is not None and n == 1:
                    # a plain step drawn ahead: its fed token is still on the device
                    masked = ahead_penalty(
                        row.penalty, lg[off : off + n], row.pending, feed
                    )
                else:
                    window = (
                        it.tokens
                        if it.tokens is not None
                        else mx.array([row.pending], dtype=mx.int32)
                    )
                    masked = window_penalty(row.penalty, lg[off : off + n], window)
                lg = mx.concatenate([lg[:off], masked, lg[off + n :]], axis=0)
                greedy = None
            if row.force:
                # the thinking budget's token at this position, not a sample
                token = mx.array(row.force[:1], dtype=mx.int32)
                report = None
                if req.logprobs:  # the forced token reports its own logprob
                    x = draw_logits(lg[off : off + 1])
                    report = _report(
                        req,
                        _report_lp(req, row_logprobs(x, normalizers=normalizers), x),
                        token,
                    )
                draws.append((it, token, report))
                row.force_drawn, row.force = row.force[:1], row.force[1:]
                continue
            if (
                req.sampling is None
                and (
                    not req.processors
                    or static_mask_only(req.processors)
                    or row.penalty is not None
                    or row.generic
                )
                and not req.logprobs
            ):
                if greedy is None:
                    greedy_norm = mx.logsumexp(lg, axis=-1, keepdims=True)
                    greedy = mx.argmax(lg - greedy_norm, axis=-1)
                    greedy_ok = None
                if checks[-1][1]:
                    # one check for every greedy row of the step (one per row cost 0.1 ms a step at four rows)
                    if greedy_ok is None:
                        greedy_ok = checked_tokens(greedy, lg, normalizer=greedy_norm)
                    checks[-1] = (normalizers, None)
                    draws.append((it, greedy_ok[off : off + n], None))
                    continue
                assert greedy_norm is not None
                normalizers.append(greedy_norm[off : off + n])
                draws.append((it, greedy[off : off + n], None))
                continue
            if row.keyed is not None:
                # window position j is generation index generated + j
                x = draw_logits(lg[off : off + n])
                lp = row_logprobs(x, normalizers=normalizers)
                tok = row.keyed.sample_positions(
                    lp, list(range(row.generated + ahead, row.generated + ahead + n))
                )
                draws.append((it, tok, _report(req, _report_lp(req, lp, x), tok)))
                continue
            if row.generic or not req.processors:
                # already processed above (or nothing to apply): every row of the window
                x = lg[off : off + n]
            else:
                try:
                    x = self._processed(
                        row,
                        lg[off : off + 1],
                        first=it.kind == "p",
                        feed=feeds.get(id(row)) if feeds else None,
                    )
                except Exception as exc:  # noqa: BLE001 - the request's own processor
                    _row_broke(row, exc)
                    x = lg[off : off + 1]
            if row.base is not None:
                x = draw_logits(x)
            lp = row_logprobs(x, normalizers=normalizers)
            tok = self._sample(row, lp, ahead)
            draws.append((it, tok, _report(req, _report_lp(req, lp, x), tok)))
        return [
            (
                it,
                tok
                if untouched is None
                else checked_tokens(
                    tok,
                    model_lg[off : off + n],
                    normalizer=norms[0] if norms and untouched else None,
                ),
                report,
            )
            for (it, tok, report), (_, off, n), (norms, untouched) in zip(
                draws, outs, checks, strict=True
            )
        ]

    # ── one step ─────────────────────────────────────────────────────────
    @contextlib.contextmanager
    def _writing(self) -> Iterator[None]:
        """Rows are being written into the shared set (the batch, the head) by the code inside, up to the evaluation that
        settles it. If anything raises, nothing of the set is used any more (``_clean_set``): a row may be in it with half
        its layers, and a write that failed was made into the buffers of the rows beside it. Where every row has its own
        caches the others are not touched: the row alone is out."""
        try:
            yield
        except BaseException:
            self._half_written = self._half_written or any(
                part is not None and part.shared_buffers
                for part in (self.batch, self.head)
            )
            raise

    def _clean_set(self) -> None:
        """Before anything reads the set: one that was left half written starts empty. Its rows start again from their
        tokens; the failure was not theirs."""
        if not self._half_written:
            return
        if self.batch.rows:
            if self.recovery.late is None:
                late = HalfWrittenError("a row that was to join these left their K/V half written")  # fmt: skip
                self.recovery.late = self.recovery.heard = late
            return  # ``Recovery._clear`` empties it
        self._empty_set()

    def _clean_empty_set(self) -> None:
        """What is half written in a set without rows holds its memory for nobody."""
        if self._half_written and not self.batch.rows:
            self._empty_set()

    def _empty_set(self) -> None:
        self.batch.reset()
        if self.head is not None:
            self.head.reset()
        self._half_written = False

    def _finish_join(self) -> None:
        """Move rows whose prompt finished into the decode batch (deferred from the prefill
        step so their first token is not delayed by it)."""
        t_join = time.perf_counter()
        pending, self._pending_join = self._pending_join, []
        heads, self._pending_heads = self._pending_heads, {}
        live = [r for r in pending if r in self.rows and not r.finished]
        if not live:
            return
        from .. import gpu_window

        gpu_window.boundary("join")
        # the prefill caches of rows that resumed a standing reply cache, kept past the join
        points = [
            (r, list(r.cache or ()) + list(r.mtp_cache or ()))
            for r in live
            if r.restore_point is not None
            or (r.reference_point is not None and r.reference_point[4] == "join")
        ]
        try:
            with self._writing():
                self.batch.join(live)
                arrays = list(self.batch.arrays())
                ready = [r for r in live if r.drafting] if self.head is not None else []
                if ready:
                    self.head.join(ready)
                    arrays += self.head.slots.arrays()
                    # The first draft waits for the next decode step: the row's first token is out
                    # already, and drafting (a chain of head forwards) would only delay it.
                    for r in ready:
                        r.head_state = heads[id(r)]
                        arrays.append(r.head_state)
                mx.eval(*arrays)
        except Exception as exc:
            if not device_failure(exc) or (
                out_of_memory(exc) and not command_failed(exc)
            ):
                # The join only reads the prefill buffers. A refused allocation or
                # host error leaves those sources intact, even if join has already
                # cleared row.cache. Return an adopted tip before recovery forgets
                # the row. A failed command still invalidates device state as usual.
                for r, caches in points:
                    if r.adopted_point is not None:
                        r.reference_point, r.adopted_point = r.adopted_point, None
                        try:
                            self._republish_reference(r, caches)
                        except Exception as publish_error:
                            logger.warning(
                                "APC: the adopted join tip could not be put back",
                                exc_info=True,
                            )
                            fallbacks.record(
                                "apc_adopted_tip_unprotected", repr(publish_error)
                            )
                            self.recovery.saw(publish_error)
                        finally:
                            r.cache = r.mtp_cache = None
            raise
        for r, caches in points:
            if r.cache is None and r.mtp_cache is None:  # both copied into slots
                self._republish_restore(r, caches)
                self._republish_reference(r, caches)
                r.adopted_point = None
            else:
                r.restore_point = None
                if r.reference_point is not None and r.reference_point[4] == "join":
                    r.reference_point = None
        logger.info(
            "round driver: %d row(s) joined the decode batch in %.1f ms, wall %.3f",
            len(live),
            (time.perf_counter() - t_join) * 1e3,
            time.time() % 1000,
        )

    def step(self) -> list[Event]:
        stall_reporter.beat()

        def work() -> list[Event]:
            self.recovery.resume()
            live = self.__dict__.get("duplex")
            if live is not None and live.ready and (not self.rows or not live.served):
                live.served = True
                live.step_for(LIVE_SLICE_S)
                return []
            if live is not None:
                live.served = False
            return self._step_impl()

        return self._guarded(work)

    def _guarded(self, work: Callable[[], list[Event]]) -> list[Event]:
        """Run ``work`` as a step: a device failure in it, or one noted since the last step, brings the rows back
        (``recovery.py``)."""
        self.failed, self._emitted, self._prefill_rows = [], [], []
        for row in [r for r in self.rows if r.broken]:
            # a failed window could not be undone (the decode set's mark): it must not be stepped again
            self.remove(row.req.handle, failed=True)
            self.failed.append(
                (
                    row.req.handle,
                    RuntimeError("the request's state is unusable after a failed step"),
                )
            )
        try:
            self.recovery.inside = True
            self._clean_set()
            self.recovery.raise_late()  # of work since the last step
            return work()
        except Exception as exc:
            if live := self.__dict__.get("duplex"):
                # Live acoustic/recurrent state cannot be replayed from a text
                # transcript. Refuse it explicitly if device state was lost.
                live.close(f"Duplex device state lost: {exc}")
            return self.recovery.recover(exc, self._emitted)
        finally:
            # an idle server makes no next step: what only a failing step needs would keep the last requests until then
            self._emitted, self._prefill_rows = [], []
            self.recovery.inside = False
            self.recovery.forget_late()
            self.layer.clear_verify_state()  # the layer's verify kernels' per-forward tables (no leak per step)

    def _step_impl(self) -> list[Event]:
        # The previous step's tokens have been handed out: publish the captured checkpoints --
        # per row (SPEC-65b Q2): a row's captures are published when THAT row has handed out its
        # first token. The old all-rows gate stayed closed while a newcomer prefilled, pinning
        # the deferred captures' whole graph exactly when concurrent prefill needed the memory.
        # While a row is still prefilling its own capture stays lazy (the runner flushes after
        # the first token, as for the batch path): flushing at every prefill step start put a
        # 32K checkpoint copy (~45 ms) in the middle of a rehearsal's prefill.
        if self._deferred_apcs:
            due = [
                a
                for a in self._deferred_apcs
                if any(r.apc is a and r.pending is not None for r in self.rows)
            ]
            if due:
                self.flush_checkpoints(due)
        if any(r.ahead is not None for r in self.rows) and not all(
            r.ahead is not None for r in self.rows
        ):
            return (
                self._settle_ahead()
            )  # a second row arrives: this step finishes first
        self._finish_join()
        if not self.rows:
            return []
        self.layer.begin_step(self.model, self.dflash is not None)
        if self._will_decode():
            if self._prefilled_last:
                # the prefill step's GPU work may still be queued: the next decode steps' times include it
                self._cost_skip = 2
            self._prefilled_last = False
            if len(self.rows) > 1 and sum(1 for r in self.rows if r.drafting) > 1:
                engagement.count(
                    "spec_under_concurrency"
                )  # a decode step with two or more drafting rows
            t0 = time.perf_counter()
            if self._t_end:
                self.gap_s += t0 - self._t_end  # the host's time between steps
            out = self._decode_step()
            self._t_end = time.perf_counter()
            self.step_s += self._t_end - t0
            if self.layer.caps.fn_trace and self.decode_steps < 3:
                logger.info(
                    "round driver: decode step %d of the burst took %.1f ms",
                    self.decode_steps + 1,
                    (self._t_end - t0) * 1e3,
                )
            self._decode_credit = max(0.0, self._decode_credit - (self._t_end - t0))
            self.decode_steps += 1
            if not self.rows:
                logger.info(
                    "round driver idle: %d decode steps (%d pipelined), %.1f ms in a step, "
                    "%.1f ms between steps; not pipelined by blocker: %s; lane one-row plan hits: %d",
                    self.decode_steps,
                    self.ahead_steps,
                    self.step_s * 1e3 / self.decode_steps,
                    self.gap_s * 1e3 / self.decode_steps,
                    dict(self.pipeline_blocked) or "none",
                    ONE_ROW_HITS[0] - self._one_row_seen,
                )
                self._one_row_seen = ONE_ROW_HITS[0]
                self.ahead_steps = 0
                self.pipeline_blocked = {}
                self.decode_steps, self.step_s, self.gap_s, self._t_end = (
                    0,
                    0.0,
                    0.0,
                    0.0,
                )
            return out
        self._t_end = 0.0
        self._prefilled_last = True
        decoding = bool(self.batch.rows)
        prefill_started = time.perf_counter()
        waiting = [r for r in self.rows if r.pending is None]
        # Shortest remainder first: a restored prompt (a few rows to run) would
        # otherwise ride behind a whole 2048-row span of a cold one (~1.9 s on the
        # 27B); it finishes in tens of milliseconds, so it goes ahead.
        out = self._prefill_isolated(self._prefill_order(waiting), decoding)
        # A checkpoint ends a row's span for the step (the snapshot is taken from
        # the cache after it), so a prompt's last atoms arrive one step apart and
        # its first token waited a whole multi-row step per atom (8 x 1K: 8.3 s for
        # a prefill that ended at 4.7 s). Rows within a chunk of their end run
        # those atoms now: the same spans, so the same bits. SPEC-68: only when
        # nothing decodes -- the loop's entry window is atom() (LONG_CHUNK=2048 at
        # long positions), so beside a decoding row it spent up to FINISH_STEPS+1
        # capped spans inside ONE step and starved that row's decode for the step's
        # whole wall time (after2's 890 ms: five 512-spans of the cold 250K row back
        # to back while the streaming row emitted nothing). The per-span cap (65b)
        # bounds each span; this loop multiplied the cap per step -- vLLM's decode-
        # first rule (decode before any prefill chunk each iteration) is what the
        # step owes a streaming row. Alone, the trailing atoms still run now.
        # (not beside a paced step: somebody may have come, and this one is long enough)
        if not decoding and (self.span_s is None or not self.exact_cuts):
            for _ in range(FINISH_STEPS):
                if any(r.memory_wait_until for r in self.rows):
                    break  # a row waits for room: no extra atoms past it
                near = [
                    r
                    for r in self.rows
                    if r.pending is None
                    and r.done > 0
                    and 0 < len(r.req.ids) - r.done <= self.atom(r.done)
                ]
                if not near:
                    break
                out += self._prefill_isolated(near, decoding)
        self._credit_prefill(time.perf_counter() - prefill_started, decoding)
        return out

    def _prefill_order(self, waiting: list) -> list:
        """The rows of the next prefill step: ``_short_first``, except around a row waiting for the SSD writer to free
        its chunk's room. No prompt younger than it starts (it would take that room, and the older one be refused at
        its deadline), and it is not ranked among the others: asked again every step, it must not be the whole step."""
        at = next((i for i, r in enumerate(waiting) if r.memory_wait_until), None)
        if at is None:
            return self._short_first(waiting)
        held = [r for r in waiting if r.memory_wait_until]
        rest = [
            r
            for i, r in enumerate(waiting)
            if not r.memory_wait_until and (i < at or r.done > 0)
        ]
        return held + (self._short_first(rest) if rest else [])

    def _short_first(self, waiting: list) -> list:
        """Prompts much shorter than the longest waiting one run first, shortest first; the
        split-invariant prefill keeps every row's bits whatever order the spans run in."""

        def left(r):
            return len(r.req.ids) - r.done

        longest = max((left(r) for r in waiting), default=0)
        limit = max(SHORT_FIRST, min(SHORT_JUMP_MAX, longest // SHORT_JUMP_RATIO))
        short = sorted((r for r in waiting if left(r) <= limit), key=left)
        if short:
            # One prefill step serves every row in it, so an 8K prompt beside a 2K one slows the 2K
            # prompt's first token (27B soak: 2K p99 4.7 -> 12.1 s): only the shortest tier goes.
            tier = max(SHORT_FIRST, SHORT_TIER_RATIO * left(short[0]))
            short = [r for r in short if left(r) <= tier]
        if not short or len(short) == len(waiting):
            self._short_streak = 0
            return short or waiting
        self._short_streak += 1
        if self._short_streak > SHORT_STREAK_MAX:
            self._short_streak = 0
            return waiting
        return short

    def _will_decode(self) -> bool:
        """Whether the next step is a decode step: rows decode and either no
        prompt waits or the last step was a prefill."""
        if not self.batch.rows:
            return False
        return (
            self._prefilled_last
            or self._decode_credit > 0
            or all(r.pending is not None for r in self.rows)
        )

    def _credit_prefill(self, elapsed: float, was_decoding: bool) -> None:
        """The shared scheduler policy, measured in GPU service time, not rounds.

        Credit is replaced after each prefill episode, never accumulated. A
        newly joined first row gets the existing bounded first-token burst.
        """
        live = self.batch.rows
        if not live:
            self._decode_credit = 0.0
            return
        early = any(r.generated < DECODE_EARLY_TOKENS for r in live)
        credit = decode_quantum(elapsed, early)
        self._decode_credit = (
            credit if was_decoding else min(credit, DECODE_FIRST_BURST_S)
        )

    @staticmethod
    def _preempt_event(items: list[Item]):
        """The cancel event of a lone background (rehearsal) request: its prefill may stop
        between layer groups when the event is set (kernels/preempt.py, as in the runner's
        ``_next_preemptible``). None for any other step."""
        # one row (a step may hold several of its segments: a span and the prompt's tail)
        if len({id(it.row) for it in items}) != 1 or not preempt.supported():
            return None
        event = getattr(items[0].row.req.handle, "cancel_event", None)
        return (
            event
            if event is not None and getattr(event, "preemptible", False)
            else None
        )

    def _preempted(self, items: list[Item], stop) -> list[Event]:
        """A preemptible prefill was cancelled inside a span: nothing of the partial span is
        kept; checkpoints captured by its completed spans are published, then the rows leave."""
        from .. import next_turn

        self.flush_checkpoints()
        for it in items:
            self.remove(it.row.req.handle)
        logger.info(
            "background prefill preempted at layer group %d (after %d layers)",
            stop.group,
            stop.layers,
        )
        next_turn.record("preempted")
        return []

    def _replay_key(self, it: Item, *, allow_finished: bool = False):
        """Replay key of a prompt's final block, or None when ``it`` is not one."""
        row = it.row
        ids = _keys(
            row.req
        )  # two images of one size share their token ids: the replayed block is keyed by content
        # An MTP head row replays too: the head's cache already holds the restored
        # prefix and its tail is re-absorbed below from the stored hidden rows (a
        # one-layer forward, as on a real step), so only the target forward is skipped.
        if (
            not self.layer.caps.replay
            or row.req.prompt_logprobs is not None
            or (row.finished and not allow_finished)
            or not replay.eligible(it.start, it.end, len(ids))
        ):
            return None
        from yunshu_engine.blocks import window_store as win

        # A row the prefix cache never planned (APC off, a capacity refusal, prompt logprobs) has no ``row.salt``;
        # its tail is still the product of this request's media / adapter / model, so the key is the same salt
        # the planned row would have (a bare token-id key would hand another image's final block to this prompt).
        salt = (
            row.salt
            if row.apc is not None
            else self.apc_salt(
                int(row.req.extra_hash),
                row.mtp_cache is not None,
                row.ngram is not None,
            )
        )
        return (
            module_cache.token(self.lm),
            self.dflash is not None,
            win.key_for(salt, ids),
        )

    def _head_lazy(self, row: _Row, advanced: dict, hidden, items: list) -> bool:
        """Keep ``row``'s head prefill queued past this step's first token (packed and Flash-Next
        rows, bounded by HEAD_LAZY_MAX of retained prompt hidden states); False evaluates it now."""
        if not self.layer.caps.lazy_head or hidden is None or id(row) not in advanced:
            return False
        # every queued span also keeps a new version of the head's KV buffers (all positions so far) alive until the graph runs
        kv_token = _head_kv_token_bytes(row)
        row.head_lazy += sum(
            it.count * int(hidden.shape[-1]) * hidden.dtype.size + it.end * kv_token
            for it in items
            if it.row is row
        )
        lazy = row.head_lazy <= HEAD_LAZY_MAX
        if not lazy:
            row.head_lazy = 0
        self._lazy_ids[id(row)] = lazy
        if lazy:
            self.lazy_heads += 1
            engagement.count("mtp_head_prefill_deferred")
            logger.info(
                "mtp head prefill deferred past the first token (lazy_heads=%d)",
                self.lazy_heads,
            )
        return lazy

    def _span_reason(self, row: _Row, start: int, end: int) -> str:
        """Why the prompt span ``start:end`` ends where it does (grid / checkpoint / tail)."""
        n = len(row.req.ids)
        atom = self.atom(start)
        on_grid = end % atom == 0
        if end == n:
            return "tail" + ("+checkpoint" if end in row.ckpts else "")
        if end in row.ckpts:
            return "grid+checkpoint" if on_grid else "checkpoint-cut"
        return "grid" if on_grid else "other"

    def _ple_admit(self, row: _Row) -> None:
        """Start reading the PLE rows of the row's first prefill span now, while it waits for its
        step (behind other rows' prefill or decode, or the rest of admission). The reads yield to
        any row read the MLX thread is waiting on (``ple_prefetch`` foreground priority)."""
        ids = row.req.ids
        if row.done >= len(ids):
            return
        try:
            pf = self.layer.ple_prefetch(self.lm)
            if pf is not None:
                budget = self._prefill_budget(
                    bool(self.batch.rows)
                )  # as the step picks it
                end = self.layer.span_end(row, row.done, budget, atom=self.atom)
                pf.submit_span(ids, row.done, end)
        except Exception as exc:  # noqa: BLE001 - a speed feature: the step reads its rows itself
            logger.warning("PLE prefetch at admission failed", exc_info=True)
            fallbacks.record("ple_prefetch_failed", lambda exc=exc: repr(exc))

    def _ple_lookahead(self, pf, items: list, budget: int, decoding: bool) -> None:
        """Start reading the PLE rows of the spans this prompt prefills next (a wrong guess costs
        a synchronous read of the missed rows, never a different value)."""
        last = items[-1]
        row, ids = last.row, last.row.req.ids
        if last.seg is None or row.done >= len(ids):
            return
        start = row.done
        for _ in range(2):  # spans read ahead of the step being built
            if start >= len(ids):
                break
            end = self.layer.span_end(
                row, start, max(budget, self._prefill_budget(decoding)), atom=self.atom
            )
            pf.submit_span(ids, start, end)
            start = end

    def _log_spans(self, items: list, span_t: list, wait_s: float) -> None:
        """One INFO line per Flash-Next prompt span of a request that is not already cached: where it
        starts and ends, why it was cut, the host time spent building its graph and the step's eval
        wait (shared by the step's spans). Logging only."""
        for i, it in enumerate(items):
            if it.seg is None:
                continue
            logger.info(
                "fn_span path=driver ids=%d span=%d:%d len=%d cut=%s submit=%.1f wait=%.1f ms"
                " (step of %d span(s))",
                len(it.row.req.ids),
                it.start,
                it.end,
                it.end - it.start,
                self._span_reason(it.row, it.start, it.end),
                (span_t[i + 2] - span_t[i + 1]) * 1e3,
                wait_s * 1e3,
                len(items),
            )

    def _record_tail(self, items: list[Item], hidden, captures) -> None:
        """Keep the final block a real forward produced for the next identical prompt."""
        for it in items:
            key = self._replay_key(it, allow_finished=True)
            it.row.replay_key = key
            if (
                key is None
                or it.seg is None
                or not it.row.req.cache_store
                or getattr(it.row, "quarantined", False)
            ):
                continue
            assert it.row.cache is not None
            try:
                replay.store(
                    key,
                    it.row.cache,
                    it.start,
                    it.end,
                    hidden[it.at : it.at + it.count],
                    [c[it.at : it.at + it.count] for c in captures],
                )
            except (
                Exception
            ) as exc:  # an optimisation only: the next repeat runs the forward
                logger.debug("round driver replay store failed", exc_info=True)
                fallbacks.record("replay_store_failed", lambda exc=exc: repr(exc))
                replay.clear()
                self.recovery.saw(exc)

    def _ckpt_inline(self, row: _Row) -> bool:
        """A checkpoint inside a streamed prefill step does not end the step: the layer-major pass snapshots each
        layer's cache as the checkpoint's span passes it (``_snapshot_tap``). Only for what that supports: the generic
        layer, one cache per decoder layer, text rows, no drafter."""
        if not self._streamed:
            return False
        if (
            not self.layer.caps.upstream_rows
            or self.dflash is not None
            or row.mtp_cache is not None
        ):
            return False
        if (
            row.cache is None
            or row.req.embeds is not None
            or row.req.position_ids is not None
        ):
            return False
        if row.req.prompt_logprobs is not None or not row.req.cache_store:
            return False
        layers = getattr(getattr(self.lm, "model", self.lm), "layers", None)
        if layers is None or len(layers) != len(row.cache):
            return False
        if row.snap_ok is None:
            row.snap_ok = self._can_snapshot(row)
            if not row.snap_ok:
                # no checkpoint is ever lost: this row keeps the step-ending rule
                expert_stream.LAYER_MAJOR["fallback_rows"] += 1
        return row.snap_ok

    def _can_snapshot(self, row: _Row) -> bool:
        """Every cache entry of the row has a snapshot form (APC's own clone): probed once per row on its fresh cache,
        so a family with a cache type that cannot be cloned never starts a snapshot it cannot finish."""
        from mlx_vlm.apc_adapters import clone_cache_entry

        for c in self.layer.apc_view(row.cache):
            try:
                ok = (
                    clone_cache_entry(c, min_capacity_tokens=None, eval_targets=[])
                    is not None
                )
            except Exception as exc:
                fallbacks.record("snapshot_probe_failed", lambda exc=exc: repr(exc))
                ok = False
            if not ok:
                logger.info(
                    "streamed prefill: cache type %s has no snapshot form; checkpoints end this row's steps",
                    type(c).__name__,
                )
                return False
        return True

    def _snapshot_tap(self, it: Item, snap: dict) -> Callable[[int, int | None], None]:
        """Callback for ``expert_stream.layer_major``: clone the caches of layers ``lo..hi`` of ``it``'s row now (evaluated,
        detached from the live cache that later spans keep growing) into ``snap``, the checkpoint at ``it.end``."""
        from mlx_vlm.apc_adapters import clone_cache_entry

        def tap(lo: int, hi: int | None) -> None:
            view = self.layer.apc_view(it.row.cache)
            last = len(view) - 1 if hi is None else min(hi, len(view) - 1)
            targets: list = []
            for i in range(lo, last + 1):
                snap["clones"][i] = clone_cache_entry(
                    view[i], min_capacity_tokens=None, eval_targets=targets
                )
                if (
                    snap["clones"][i] is None
                ):  # probed at admission, so this is a bug: never silent
                    expert_stream.LAYER_MAJOR["skipped"] += 1
                    logger.error(
                        "APC checkpoint snapshot of layer %d failed at %d", i, it.end
                    )
            if targets:
                mx.eval(targets)

        return tap

    def _layer_major_block(self, items: list[Item]) -> str:
        """Why this step's spans cannot run layer-major (``expert_stream.layer_major``); "" when they can. It runs one
        row's spans interleaved, so: text spans of one row, no per-row model state, scoring or drafter captures."""
        row = items[0].row
        if self.dflash is not None:
            return "drafter captures"
        if len(items) < 2:
            return "one span"
        if any(it.row is not row or it.seg is None for it in items):
            return "several rows"
        if row.req.embeds is not None or row.req.position_ids is not None:
            return "media"
        if row.req.prompt_logprobs is not None:
            return "prompt scoring"
        from . import generic

        if any(hasattr(self.lm, n) for n in generic.STATE_ATTRS):
            return "per-row model state"
        return ""

    def _prefill_isolated(self, waiting: list[_Row], decoding: bool) -> list[Event]:
        """``_prefill_step`` whose failure ends only the rows in it (``failed``). Until its first eval a prefill step writes
        only its own rows' caches, so rows already decoding are intact -- provided their state was evaluated before it
        began (a queued command that fails late would otherwise surface in here) and still evaluates afterwards; else
        everyone fails, as for any other step. A row ``chunk_gate`` refuses ends the same way before the step."""
        gate = getattr(self, "chunk_gate", None)
        if gate is not None:
            budget = self._prefill_budget(decoding)
            for r in list(waiting):
                if r.done == 0:
                    continue  # admission has just judged this prompt
                exc = gate(r, min(budget, len(r.req.ids) - r.done))
                if exc is None:
                    continue
                waiting.remove(r)
                if exc is CHUNK_WAIT:
                    continue  # asked again next step; the row keeps its cache and the others go on
                if r.generated:
                    # it reads its prompt again after a failed step and has already answered
                    self.recovery.hold(r, str(exc))
                    continue
                self.remove(r.req.handle)  # its cache is healthy: kept as far as it got
                self.failed.append((r.req.handle, exc))
        if gate is not None and not waiting:
            if not decoding:
                time.sleep(0.02)  # nothing to run until the writer is done: do not spin
            return []
        if self.batch.rows:
            mx.eval(*self.live_kv_arrays())
        self._prefill_open = None
        try:
            return self._prefill_step(waiting, decoding)
        except Exception as exc:
            items, self._prefill_open = self._prefill_open, None
            if not items or (
                device_failure(exc) and any(it.row.generated for it in items)
            ):
                raise  # a row that already answers is in it: it is brought back, not ended
            logger.error(
                "prefill step failed; ending only its %d row(s)",
                len({id(it.row) for it in items}),
                exc_info=True,
            )
            fallbacks.record("prefill_step_failed", repr(exc))
            exc.__traceback__ = None  # its frames hold the step's arrays
            handles = list({id(it.row): it.row.req.handle for it in items}.values())
            del items
            self._prefill_rows = []
            for handle in handles:
                self.remove(handle, failed=True)
            self.failed += [(handle, exc) for handle in handles]
            # a second failed command of this step surfaces here, not in the survivors' next decode step
            with contextlib.suppress(Exception):
                mx.synchronize()
            mx.clear_cache()
            if self.rows:
                mx.eval(*self.live_kv_arrays())  # raises: the survivors are not intact
            return []

    def _prefill_step(self, waiting: list[_Row], decoding: bool) -> list[Event]:
        from .. import gpu_window

        gpu_window.boundary(
            "prefill"
        )  # a prefill is not steady decode: no window spans it
        items: list[Item] = []
        budget, atom = self._prefill_plan(decoding)
        budget_at_start = budget
        at = 0
        blocked = False
        for r in waiting:
            ids = r.req.ids
            if blocked and len(ids) - r.done > budget:
                # Oldest prompt first: a long prompt that cannot finish in
                # this step is not interleaved with younger long prompts
                # (that would delay every first token to the last one's);
                # prompts that fit in what is left of the budget still ride along.
                continue
            while budget > 0 and r.done < len(ids):
                start = r.done
                end = self.layer.span_end(
                    r,
                    start,
                    budget,
                    atom=atom,
                    scoring=r.req.prompt_logprobs is not None,
                )
                assert r.cache is not None
                chunk = mx.array(ids[start:end], dtype=mx.int32)
                items.append(
                    Item(
                        "p",
                        r,
                        Segment(
                            r.cache,
                            chunk,
                            self.chunk,
                            self.long_from,
                            self.long_chunk,
                            embeds=None
                            if r.req.embeds is None
                            else r.req.embeds[start:end],
                            position_ids=None
                            if r.req.position_ids is None
                            else r.req.position_ids[:, start:end],
                            split=self.plan_split,
                        ),
                        start,
                        end,
                        at,
                        end - start,
                    )
                )
                r.done = end
                at += end - start
                budget -= end - start
                if end in r.ckpts and not self._ckpt_inline(r):
                    break  # the checkpoint is stored after this span
            if r.done < len(ids):
                blocked = True
        if not items:
            return []
        self._prefill_open = items
        self._prefill_rows = list({id(it.row): it.row for it in items}.values())
        tm = fn_ttft.Timer()
        tm.segs = len(items)
        span_t: list[float] = [time.perf_counter()]
        captures: list[mx.array] = []
        entry = None
        tail_key = None
        if len(items) == 1 and items[0].seg is not None:
            tail_key = self._replay_key(items[0])
            items[0].row.replay_key = tail_key
            if tail_key is not None:
                assert items[0].row.cache is not None
                entry = replay.lookup(
                    tail_key, items[0].row.cache, items[0].start, items[0].end
                )
        tm.mark_part("replay")
        snaps: dict[
            int, dict
        ] = {}  # per item whose checkpoint lies inside a layer-major step: per-layer clones
        hidden: mx.array | None = None
        if entry is not None:
            assert items[0].row.cache is not None
            replay.restore(entry, tail_key, items[0].row.cache)
            tm.mark_part("replay")
            hidden = entry.hidden
            captures = list(entry.captures)
        else:
            ev = self._preempt_event(items)
            # Flash-Next spans read their PLE rows from SSD: the following spans' rows are read on a
            # background thread while this step runs on the GPU (None when the table is in memory)
            pf = self.layer.ple_prefetch(self.lm)
            try:
                with preempt.scope(ev) if ev is not None else contextlib.nullcontext():
                    # Every segment runs the engine's own prefill forward (nax matmul, prefill
                    # kernels, chunked GDN under prefill_scope), as the lane does: a segment's
                    # bits are what it would be alone in a step, so one forward per segment
                    # keeps the arithmetic of the packed form. The prompt's KV is reserved once.
                    parts: list[mx.array] = []
                    per_seg: list[list[mx.array]] = []

                    def run_item(it: Item) -> None:
                        span_t.append(
                            time.perf_counter()
                        )  # host time of the previous item
                        if it.seg is None:
                            return
                        reserve_prompt_kv(it.row.cache, len(it.row.req.ids))
                        tm.mark_part("kv")
                        if pf is not None:
                            pf.begin(len(it.row.req.ids), it.start, it.end)
                        tm.mark_part("ple")
                        got: list[mx.array] = []
                        at = it.row.inline_at
                        with (
                            span.rewind_scope(it.end - at)
                            if at
                            and it.start < at
                            and it.end == len(it.row.req.ids)
                            and it.row.apc is not None
                            and it.row.req.cache_store
                            else contextlib.nullcontext()
                        ):
                            out = self.layer.prefill(
                                it.row,
                                it.seg,
                                it.start,
                                it.end,
                                capture_ids=self.dflash.capture_ids
                                if self.dflash
                                else (),
                                captured=got if self.dflash else None,
                            )
                        tm.mark_part("pre")
                        if out is not None:
                            parts.append(out)
                        if (
                            self.layer.caps.per_token_rows
                            and it.row.req.prompt_logprobs is not None
                        ):
                            from .prompt_logprobs import score_span

                            h = parts[-1]
                            for offset in range(0, it.count, 32):
                                score_span(
                                    it.row,
                                    it.start + offset,
                                    self._logits(h[offset : offset + 32]),
                                )
                        per_seg.append(got)
                        if pf is not None:
                            wait_s, asked, served = pf.take_stats()
                            logger.info(
                                "fn_ple span=%d:%d ple_wait=%.1f ms rows=%d prefetched=%d"
                                " (before: %.1f ms %d rows; row cache %d/%d hits, %.1f MB)",
                                it.start,
                                it.end,
                                wait_s * 1e3,
                                asked,
                                served,
                                pf.before[0] * 1e3,
                                pf.before[1],
                                pf.cache_hits,
                                pf.cache_lookups,
                                pf.cache_bytes() / 1e6,
                            )
                        tm.mark_part("ple")

                    why = "" if pf is None else "ple prefetch"
                    if self._streamed:
                        why = why or self._layer_major_block(items)
                        logger.info(
                            "streamed prefill step: %d spans, %d tokens (budget %d, checkpoints %s), layer-major %s, %s",
                            len(items),
                            sum(it.end - it.start for it in items),
                            budget_at_start,
                            items[0].row.ckpts if items else [],
                            "on" if not why else f"off ({why})",
                            expert_stream.LAYER_MAJOR,
                        )
                    # checkpoints inside the step (not at its last span): snapshots taken while the span passes
                    taps: list = [None] * len(items)
                    for j, it in enumerate(items[:-1]):
                        if (
                            it.end in it.row.ckpts
                            and it.seg is not None
                            and it.row.req.cache_store
                            and it.row.apc is not None
                        ):
                            snaps[id(it)] = {
                                "clones": [None] * len(cast(list, it.row.cache))
                            }
                            taps[j] = self._snapshot_tap(it, snaps[id(it)])
                    tm.mark_part("snap")
                    if self._streamed and not why:
                        # streamed experts: the step's spans run layer by layer, each layer's experts read once
                        expert_stream.layer_major(
                            [partial(run_item, it) for it in items], taps
                        )
                    else:
                        for j, it in enumerate(items):
                            run_item(it)
                            if taps[j] is not None:
                                taps[j](0, None)
                                tm.mark_part("snap")
                    if pf is not None:
                        pf.end_span()
                        self._ple_lookahead(pf, items, budget, decoding)
                    tm.mark_part("ple")
                    span_t.append(time.perf_counter())
                    if not self.layer.caps.per_token_rows:
                        # rows of ``hidden`` are the logits of the prompts finished this step: an item
                        # owns one row if it ends its prompt, none otherwise
                        run = 0
                        for it in items:
                            ends = int(it.end == len(it.row.req.ids))
                            it.at, it.count = run, ends
                            run += ends
                    hidden = (
                        None
                        if not parts
                        else parts[0]
                        if len(parts) == 1
                        else mx.concatenate(parts, axis=0)
                    )
                    if self.dflash is not None and per_seg:
                        captures = [
                            mx.concatenate([g[layer] for g in per_seg], axis=0)
                            for layer in range(len(per_seg[0]))
                        ]
            except preempt.PreemptedError as stop:
                if pf is not None:
                    pf.cancel()
                return self._preempted(items, stop)
            except Exception:
                if pf is not None:
                    pf.cancel()
                raise
        tm.mark_part("rest")  # submit ends here: it is the sum of its parts
        # hidden is None on a generic-layer step where no prompt ends (_draw then picks nothing)
        draws = self._draw(items, hidden)
        tm.mark("draw")
        # Evaluate every cache the step advanced, not only what feeds a token:
        # a prompt chunk that emits nothing would otherwise stay a lazy graph
        # on top of the previous chunk's, and a long prompt becomes one graph
        # holding every chunk's KV buffer version until its last chunk.
        advanced = {id(it.row): it.row for it in items}
        t_eval = time.perf_counter()
        mx.eval(
            *[d[1] for d in draws],
            *[a for d in draws if d[2] for a in d[2]],
            *[a for r in advanced.values() for a in cache_buffers(cast(list, r.cache))],
        )
        if self.span_s is not None and at:
            self._paced_rate = at / max(time.perf_counter() - span_t[0], 1e-3)
        # from here on the step writes shared state (drafter rings, head batch): a failure fails everyone
        self._prefill_open = None
        tm.mark("wait")
        if self.layer.caps.fn_trace and len(span_t) == len(items) + 2:
            self._log_spans(items, span_t, time.perf_counter() - t_eval)
        events: list[Event] = []
        for it, tok, extra in draws:
            self._emit(it.row, [int(tok.tolist()[0])], extra, events)
        tm.mark("emit")
        if entry is None:
            self._record_tail(items, hidden, captures)
        tm.mark("ckpt")
        if self.dflash is not None and captures:
            self.dflash.absorb(items, captures)
        tm.mark("capture")
        # prompt chunks of draftable rows feed their MTP head, in order
        absorb: dict[int, tuple] = {}
        for it in items:
            row = it.row
            if row.mtp_cache is None or row.finished:
                continue
            ids = row.req.ids
            nxt = ids[it.start + 1 : it.end]
            tail_tok = ids[it.end] if it.end < len(ids) else row.pending
            assert tail_tok is not None
            nxt.append(tail_tok)
            absorb_entry = absorb.setdefault(id(row), (row, [], [], []))
            absorb_entry[1].extend(nxt)
            # rows with an MTP head run the packed / Flash-Next layer: hidden holds every span row
            absorb_entry[2].append(cast(mx.array, hidden)[it.at : it.at + it.count])
            if row.req.position_ids is not None:
                absorb_entry[3].append(row.req.position_ids[:, it.start : it.end])
        live = list(absorb.values())
        heads = {}
        if live:
            outs = self.head.absorb_prompt(
                [
                    (r, t, mx.concatenate(h, axis=0))
                    + ((mx.concatenate(pos, axis=1),) if pos else ())
                    for r, t, h, pos in live
                ]
            )
            heads = {id(e[0]): o for e, o in zip(live, outs, strict=True)}
        tm.mark("head")

        def ended(row: _Row) -> bool:
            # a dead end on the first token is the grammar's fault, not the prompt's: its checkpoint is kept
            return row.finished and not row.faulted

        for it in items:
            if getattr(it.row, "quarantined", False):
                continue
            if (
                it.row.inline_at
                and it.seg is not None
                and it.start < it.row.inline_at
                and it.end == len(it.row.req.ids)
            ):
                self._store_inline(
                    it
                )  # the checkpoint inside the final span: no tail pass follows
            snap = snaps.get(id(it)) if entry is None else None
            # a snapshot taken inside this layer-major step is stored even if the row ended at its first token (max_tokens 1:
            # _emit has finished it); only a checkpoint read from the live cache needs a row still running
            if it.end in it.row.ckpts and snap is None and ended(it.row):
                # nothing to read the checkpoint from (the live cache has moved on or the row left): counted, never silent
                self._store_dropped("row_finished", it)
            if it.end in it.row.ckpts and (snap is not None or not ended(it.row)):
                if snap is None:
                    self._store_checkpoint(it.row, it.end)
                elif all(c is not None for c in snap["clones"]):
                    self._store_checkpoint(it.row, it.end, snap=(snap["clones"], []))
                    expert_stream.LAYER_MAJOR["snapshots"] += (
                        1  # offered; "skipped" counts the ones APC declined
                    )
                else:
                    expert_stream.LAYER_MAJOR["skipped"] += 1
                    self._store_dropped("snapshot_missing", it)
                    logger.error(
                        "APC checkpoint at %d skipped: a layer snapshot is missing",
                        it.end,
                    )
        tm.mark("ckpt")
        gone = [r for r in self.rows if r.finished]
        self.rows = [r for r in self.rows if not r.finished]
        # a request that ends at its first token (a rehearsal, max_tokens 1) leaves from here: its
        # K/V buffers go to the restore pool like those of a row that decoded to its end
        self._release(gone)
        joined = [
            r
            for r in advanced.values()
            if r.pending is not None and not r.finished and r.done == len(r.req.ids)
        ]
        for r in joined:
            r.n = len(r.req.ids)
        # Joining the decode batch (slot copy, the drafter's context ring: a drafter forward over
        # the window) is not needed for the first token, which is out below: it runs at the start
        # of the next step, after the caller has handed the token on.
        self._pending_join.extend(joined)
        self._pending_heads.update(
            {id(r): heads[id(r)] for r in joined if id(r) in heads}
        )
        arrays = [a for r in self.rows if r.cache for a in cache_buffers(r.cache)]
        # The MTP head's prompt prefill (one layer over every prompt row, 3-5% of a cold prefill)
        # stays queued while its hidden states fit HEAD_LAZY_MAX: the first token does not
        # wait for it. A row that joins evaluates it in _finish_join, after the token is out.
        arrays += [
            a
            for r in self.rows
            if r.mtp_cache and not self._head_lazy(r, advanced, hidden, items)
            for a in cache_buffers(r.mtp_cache)
        ]
        arrays += [
            h for k, h in self._pending_heads.items() if not self._lazy_ids.get(k)
        ]
        mx.eval(*arrays)
        tm.mark("tail")
        for r in advanced.values():
            if r.tm is None:
                r.tm = fn_ttft.Timer()
                r.tm.t0 = tm.t0
            else:
                # the turns of other rows between this row's own prefill steps: real time inside the
                # request's span that no stage claimed (fn_ttft ``stand``, ``x_yunshu.wait_ms``)
                r.stood_s += r.tm.note_gap(tm.t0)
            r.tm.merge(tm)
            if (
                r.done == len(r.req.ids)
                and r.hit < len(r.req.ids)
                and self.layer.caps.fn_trace
            ):
                r.tm.log("driver", len(r.req.ids), r.hit)
                r.tm = None
        self.steps += 1
        return events

    lazy_heads = (
        0  # steps whose MTP head prompt prefill stayed queued past the first token
    )
    ahead_steps = 0  # decode steps taken from a queued next step (pipelined plain rows)
    pipeline_blocked: dict[
        str, int
    ]  # steps since idle that did not pipeline, by blocker (set in __init__)
    _open = (
        False  # the decode set holds the queued next step's forward, not yet committed
    )

    def _pipeline_blockers(self) -> list[str]:
        """Why this step cannot queue the next one before reading its own tokens (empty: it can). Each
        name is a key of ``PIPELINE_BLOCKERS`` (the reason it blocks)."""
        rows = self.rows
        checks = {
            "dflash": self.dflash is not None
            and not getattr(self.dflash, "plain_now", False),
            "head": self.head is not None,
            "batch": len(self.batch.rows) != len(rows),
            "ngram": any(r.ngram is not None for r in rows),
            "force": any(r.force for r in rows),
            "failed_step": any(
                r.replay or r.failures or r.queue_failures > 1 for r in rows
            ),
            "guide": any(r.req.guide is not None for r in rows),
            "processors": any(
                r.req.processors
                and not static_mask_only(r.req.processors)
                and not pipelinable_only(r.req.processors)
                for r in rows
            ),
            "budget": any(r.req.budget is not None for r in rows),
            "sampling": any(
                r.req.sampling is not None and r.miro is not None for r in rows
            ),
            "penalty": any(
                r.penalty is not None
                and (r.generic or r.drafting or r.ngram is not None)
                for r in rows
            ),
        }
        assert checks.keys() == PIPELINE_BLOCKERS.keys()
        return [k for k, v in checks.items() if v]

    def _pipeline_ok(self) -> bool:
        """Plain decode rows (greedy, one token per row and step) queue step N+1 before reading step N,
        as the stock loop's ``async_eval`` of the next step: nothing host-side can change the next token."""
        blockers = self._pipeline_blockers()
        for name in blockers:
            self.pipeline_blocked[name] = self.pipeline_blocked.get(name, 0) + 1
        if blockers and len(self.rows) == 1 and not self.rows[0].ahead_logged:
            self.rows[0].ahead_logged = True
            logger.info("round driver: row not pipelined: %s", ",".join(blockers))
        if not blockers:
            for r in self.rows:
                if (
                    r.req.processors or r.req.sampling is not None
                ) and not r.pipelined_counted:
                    r.pipelined_counted = True
                    engagement.count(
                        "pipelined_sampled_rows"
                        if r.req.sampling is not None
                        else "pipelined_masked_rows"
                    )
        return not blockers

    def _close_open(self, survivors: bool) -> None:
        """Settle the queued next step's forward in the decode set. Rows that stay keep it: its input was
        their last emitted token, so committing it whole is the position they need. When no row stays, it is
        dropped (its input was the last emitted token: the reply's cache holds one position more than a
        normal finish unless the set can undo it, see ``DecodeSet.drop_open``)."""
        if not self._open:
            return
        self._open = False
        if survivors:
            commit_rows(self.batch, [1] * len(self.batch.rows))
        else:
            self.batch.drop_open()

    def _drop_ahead(self, gone: list[_Row] | None = None) -> None:
        """Forget the queued next step of rows that leave (stop, cancel; default: all): only their output
        token is dropped. Rows that stay keep theirs, so the decode set's open forward is committed first."""
        leaving = {id(r) for r in (self.batch.rows if gone is None else gone)}
        self._close_open(any(id(r) not in leaving for r in self.batch.rows))
        for r in self.batch.rows:
            if id(r) in leaving:
                r.ahead = None

    def _settle_ahead(self) -> list[Event]:
        """Finish the queued next step of every row that has one (its token is the row's correct next token:
        the same M=1 arithmetic), so the batch can change shape with no position to trim."""
        events: list[Event] = []
        rows = [r for r in self.rows if r.ahead is not None]
        toks = cast(
            list[int], mx.concatenate([r.ahead.reshape(-1) for r in rows]).tolist()
        )
        for row, tok in zip(rows, toks, strict=True):
            extra, row.ahead, row.ahead_extra = row.ahead_extra, None, None
            self.ahead_steps += 1
            self._emit(row, [tok], extra, events)
        # kept whole, also for the rows that finished here: the queued forward's input is the token BEFORE the one just
        # emitted, a position a normal finish holds (only _drop_ahead rolls a queued step back)
        self._close_open(True)
        gone = [r for r in rows if r.finished]
        self.rows = [r for r in self.rows if not r.finished]
        self._release(gone)
        self.steps += 1
        return events

    def _forward(self, rows: list[_Row], lens: list[int], tokens: mx.array) -> mx.array:
        """The window forward of every layer: each row's window is opened (``begin_window``) first, and a failed
        forward aborts them all (``abort``), so a cache never keeps a half-written window."""
        for row, n in zip(rows, lens, strict=True):
            self.batch.begin_window(row, int(n))
        try:
            hidden = cast(mx.array, self.batch.forward(lens, tokens))
            at = 0
            for b, (row, n) in enumerate(zip(rows, lens, strict=True)):
                tap = row.speech_tap
                if getattr(tap, "generated", False):
                    kept = (
                        self.batch.speech_hiddens[b]
                        if self.layer.caps.identity_logits
                        else hidden[at : at + n]
                    )
                    tap.stage(
                        row.n - len(row.req.ids), tokens[at : at + n].tolist(), kept
                    )
                at += n
            return hidden
        except BaseException:
            self.batch.abort()
            raise

    def _queue_ahead(self, rows: list[_Row], draws: list) -> None:
        """Queue step N+1 of plain rows on the device before step N's tokens are read: commit step N's
        forward whole (a plain window is one token), run the next forward on the lazy tokens and
        leave its forward open for the next step (or the rows that leave) to settle. The tokens only are
        evaluated: every layer's cache write is an ancestor of them, and listing the cache arrays as
        outputs keeps their old buffers alive, so the next step's in-place write copies the whole cache
        (-12% decode at 8K on Qwen2.5-3B, growing with context)."""
        self._close_open(True)
        if not any(r.generated + 2 <= r.req.max_tokens for r in rows):
            mx.async_eval(*[d[1] for d in draws], *_report_arrays(draws))
            return
        mx.async_eval(
            *[d[1] for d in draws], *_report_arrays(draws)
        )  # step N runs while step N+1's graph is built
        tokens = safe_tokens(
            mx.concatenate([d[1].reshape(-1) for d in draws]).astype(mx.int32)
        )
        hidden = self._forward(rows, [1] * len(rows), tokens)
        self._open = True
        items = [Item("d", r, None, 0, 0, i, 1) for i, r in enumerate(rows)]
        feeds = {
            id(r): safe_tokens(d[1].reshape(-1))
            for r, d in zip(rows, draws, strict=True)
        }
        nxt = self._draw(items, hidden, ahead=1, feeds=feeds)
        for row, (_, tok, rep) in zip(rows, nxt, strict=True):
            row.ahead = tok
            row.ahead_extra = rep
        mx.async_eval(*[r.ahead for r in rows], *_report_arrays(nxt))

    def _decode_step(self) -> list[Event]:
        # Pipelining is decided HERE, once, for every layer kind and batch type, before any layer-specific step (a DFlash
        # batch included): a step that does not pipeline logs and counts its blocker (``_pipeline_ok``), never silently.
        if self.dflash is not None and hasattr(self.dflash, "wants_plain"):
            # a lane that can take the plain step for this round (every row's source is plain) hands it to the driver's pipelined path
            self.dflash.plain_now = False
            # a dmtp lane's other step is the head's MTP round, which the head blocks from pipelining by design
            ignored = {"dflash"} | (
                {"head"} if getattr(self.dflash, "head", None) else set()
            )
            if not set(self._pipeline_blockers()) - ignored:
                self.dflash.plain_now = self.dflash.wants_plain(self)
        plain = self._pipeline_ok()
        if self.dflash is not None and not getattr(self.dflash, "plain_now", False):
            if any(r.ahead is not None for r in self.rows):
                return (
                    self._settle_ahead()
                )  # a queued plain step is finished before the lane's round
            return cast(list[Event], self.dflash.step(self))
        queued = [r.ahead is not None for r in self.rows]
        if any(queued) and not (plain and all(queued)):
            return self._settle_ahead()
        prof = getattr(self, "_mtp_profile", None)
        if prof is None:
            self._mtp_profile = prof = RoundProfile()
        if not prof.on:
            gpu_window.tick(capture_kernels=False)
        if not plain:
            prof.begin()
        gpu_window.mark("plain.graph" if plain else "mtp.graph")
        started = time.perf_counter()
        late = [r for r in self.batch.rows if r.head_state is not None]
        if late:
            self._draft(late, mx.stack([r.head_state for r in late]))
            for r in late:
                r.head_state = None
        rows = list(self.batch.rows)
        if plain:
            lens = [1] * len(rows)
            used_drafts = [0] * len(rows)
            at = len(rows)
            want_hidden = False
            if self.layer.caps.ngram:
                self.batch.want_hidden = False
            head_rows: list[tuple[int, _Row]] = []
            early_out: mx.array | None = None
            early_seeds: mx.array | None = None
            head = self.head
            items = [Item("d", r, None, 0, 0, i, 1) for i, r in enumerate(rows)]
            if all(r.ahead is not None for r in rows):
                # the previous step queued this step's forward: its tokens are the rows' next tokens
                draws = [
                    (it, r.ahead, r.ahead_extra)
                    for it, r in zip(items, rows, strict=True)
                ]
                for r in rows:
                    r.ahead = None
                    r.ahead_extra = None
                self.ahead_steps += 1
            else:
                tokens = mx.array([r.pending for r in rows], dtype=mx.int32)
                hidden = self._forward(rows, lens, tokens)
                self._open = True  # settled by _queue_ahead
                draws = self._draw(items, hidden)
        else:
            # The drafts are still a lazy graph (the previous step queued the
            # chain and returned before it ran): the window's tokens are built on
            # the device, so this step's graph is built while the chain runs.
            lens, parts, used_drafts, wins = [], [], [], []
            for r in rows:
                if r.replay:
                    r.draft_dev, r.nd = None, 0  # the head's own drafts are not asked
                    forced = self._forced_window(r, self._replay_width)
                else:
                    forced = self._forced_window(
                        r, MAX_DECODE_TOKENS
                    ) or self._ngram_window(r)
                if forced:
                    r.draft_dev = mx.array(forced, dtype=mx.int32)
                    r.nd = len(forced)
                use = (
                    r.nd if r.draft_dev is not None and (r.replay or not r.force) else 0
                )
                parts.append(mx.array([r.pending], dtype=mx.int32))
                if use:
                    parts.append(r.draft_dev)
                wins.append(
                    mx.concatenate(parts[-2:])
                    if use
                    and (r.penalty is not None or r.generic or r.req.guide is not None)
                    else None
                )
                lens.append(1 + use)
                used_drafts.append(use)
            if prof.on:
                prof.mark("plan", *parts)
            want_hidden = self.layer.caps.ngram and any(
                r.ngram is not None and r.ngram.needs_hidden for r in rows
            )
            if self.layer.caps.ngram:
                self.batch.want_hidden = want_hidden
                # several rows share the round: each ngram row's forward is timed on its own
                self.batch.time_rows = len(rows) > 1
            hidden = self._forward(rows, lens, mx.concatenate(parts))
            items, at = [], 0
            for r, n, win in zip(rows, lens, wins, strict=True):
                items.append(Item("d", r, None, 0, 0, at, n, tokens=win))
                at += n
            draws = self._draw(items, hidden)

            # Early absorb: the head reads (target token, hidden) at every window
            # position inside this step's graph, and its greedy readout is the
            # row's next first draft whichever position the row keeps. The host
            # only picks which position, so drafting the next window starts at
            # once instead of after a second dependent pass.
            head_rows = [(b, r) for b, r in enumerate(rows) if r.hslot is not None]
            early_out = None
            early_seeds = None
            head = self.head
            if head_rows and head is not None:
                T = max(lens)
                idx = mx.array(
                    [
                        [items[b].at + min(j, lens[b] - 1) for j in range(T)]
                        for b, _ in head_rows
                    ],
                    dtype=mx.int32,
                )
                flat = mx.concatenate([d[1] for d in draws]).astype(mx.int32)
                early_out, early_seeds = head.absorb_window(
                    [r for _, r in head_rows], flat[idx], hidden[idx]
                )
            mx.async_eval(
                *[d[1] for d in draws],
                *[a for d in draws if d[2] for a in d[2]],
                *self.batch.arrays(),
                *(
                    [early_out, early_seeds, *head.slots.arrays()]
                    if early_out is not None and early_seeds is not None and head
                    else []
                ),
            )
            if prof.on:
                prof.mark("verify", *[d[1] for d in draws], early_out, early_seeds)
        window_tokens: list[list[int]]
        draft_tokens: list[list[int]]
        if plain:
            try:
                self._queue_ahead(rows, draws)
            except Exception as exc:
                for r in rows:
                    r.queue_failures += 1
                if device_failure(exc):
                    raise  # the draws may be part of what failed
                # an error of our own code: what is drawn is good and goes out, the next step raises the error
                self.batch.abort()
                self._open = False
                for r in rows:
                    r.ahead = r.ahead_extra = None
                logger.error("the next step could not be queued", exc_info=True)
                exc.__traceback__ = None
                self.recovery.late = exc
            gpu_window.mark("plain.readback")
            # the tokens themselves, no new graph node: a concatenate or astype here would be queued behind
            # the next step's forward and the read would wait for it
            window_tokens = [d[1].tolist() for d in draws]
            draft_tokens = [[] for _ in draws]
        else:
            gpu_window.mark("mtp.readback")
            window_tokens, draft_tokens = round_readback(
                [d[1] for d in draws], rows, used_drafts
            )  # the round's one token-ID readback
        step_s = time.perf_counter() - started
        gpu_window.mark("plain.host_emit" if plain else "mtp.host_accept_emit")
        # forward cost: from when the GPU could start it (the chain before it
        # is not part of the forward) to now
        gpu_free = self._chain_t + self.chain_ms * self._chain_deep / 1e3
        ms = (time.perf_counter() - max(started, gpu_free)) * 1e3
        # a row's first decode steps carry one-time work (the head's queued prompt absorb, first
        # kernel shapes): recorded, they priced a one-token window above a seven-token one and the
        # allocator then drafted deep for the whole reply (fndepth-b7 prose 8K -40%)
        # Steps right after a prefill step are not recorded either: another request's queued prefill span was
        # billed to them and priced a two-token window at 55.6 ms instead of ~16 (production 12-09: MTP drafted
        # nothing for 22 minutes)
        if self._cost_skip:
            self._cost_skip -= 1
        elif not plain and ms > 0 and all(r.generated >= COST_WARM_STEPS for r in rows):
            # tagged with the verify dispatch path this step ran: a per-row-regime step feeds
            # the per-row curve, a batched-regime step the batched one, so each regime's
            # allocation prices from measured steps of its own path (SPEC-27 lead review 12-15)
            self._cost_curve(len(rows), self._verify_mode(len(rows))).observe(at, ms)
        self._chain_deep = 0
        engagement.step(sum(lens), self.batch)

        events: list[Event] = []
        used_all: list[int] = []
        for b, ((it, _tok, extra), toks, draft) in enumerate(
            zip(draws, window_tokens, draft_tokens, strict=True)
        ):
            row = it.row
            window = [row.pending, *draft]
            # the stop set ends the walk where the commit trim ends the row: a round that
            # finishes the request never counts positions past its stop token (SPEC-45 L010)
            keep = len(
                accept(
                    cast(int, row.pending),
                    Proposal(tuple(draft)),
                    toks,
                    self.stop_tokens,
                ).path
            )
            if len(window) > 1 and not row.replay:
                self._observe(row, len(window) - 1, keep - 1)
                if row.ngram is not None and not row.copy_run:
                    row.ngram.observe(len(window) - 1, keep - 1)
                    self.drafted += (
                        len(window) - 1
                    )  # the chain's _draft counts only the head's rows
            # a stop, the length limit or the thinking budget can cut the
            # window short: the cache keeps what was emitted
            used = self._emit(row, toks[:keep], extra, events)
            if row.ngram is not None:
                row.ngram.observe_step(
                    len(window),
                    row.propose_s + self.batch.row_s[b]
                    if len(rows) > 1 and self.batch.row_s[b] is not None
                    else step_s,
                )
            if used and row.ngram is not None and row.ngram.taps:
                # a block drafter's context: the tap hiddens of the positions the target kept
                row.ngram.absorb(self.batch.taps[b][:used])
            if row.ngram is not None and row.ngram.needs_hidden:
                # the target's hidden state at the last kept position: the assistant's next proposal reads it
                kept = self.batch.hiddens[b]
                row.ngram.carry(
                    kept[0, max(used, 1) - 1]
                    if want_hidden and kept is not None
                    else None
                )
            used_all.append(used)
        gpu_window.mark("mtp.commit")
        if (
            not plain
        ):  # plain rows' forwards were committed whole as the next step was queued
            commit_rows(self.batch, used_all)
        gpu_window.mark("mtp.post_commit")
        gone = [r for r in rows if r.finished]
        if plain and gone:
            self._drop_ahead(gone)
        self.rows = [r for r in self.rows if not r.finished]
        for b, r in head_rows:
            if r.finished:
                # the early absorb wrote every kept position of the last window into the head's KV:
                # the head is level with the target, so the reply's head cache can be stored
                r.hn += used_all[b]
        self._release(gone)
        if early_out is not None:
            alive = [(i, b, r) for i, (b, r) in enumerate(head_rows) if not r.finished]
            for _, b, r in alive:
                r.hn += used_all[b]  # the positions it kept stay in the head's KV
            if alive:
                at_last = [used_all[b] - 1 for _, b, _ in alive]
                heads = early_out[
                    mx.array([i for i, _, _ in alive], dtype=mx.int32),
                    mx.array(at_last, dtype=mx.int32),
                ]
                assert early_seeds is not None
                first = early_seeds[
                    mx.array([i for i, _, _ in alive], dtype=mx.int32),
                    mx.array(at_last, dtype=mx.int32),
                ]
                gpu_window.mark("mtp.next_draft")
                self._draft([r for _, _, r in alive], heads, first)
        if prof.on and not plain:
            prof.mark("commit", *self.batch.arrays())
            prof.end([id(r) for r in rows], None)
            for r in gone:
                prof.finish(id(r))
        gpu_window.mark("mtp.return")
        self.steps += 1
        return events

    def _forced_window(self, row: _Row, width: int) -> list[int]:
        """Plan a forced decode window without advancing the live guide.

        Feed the pending token and the forced prefix, then verify all target draws,
        including the bonus after that prefix. Planning stops before stop/guide-entry
        tokens, so a boundary can only be the final draw. Thinking-budget rows stay
        serial. Generic window rounding remains opt-in with the existing False default.
        """
        if row.replay:
            return cast(list[int], row.replay[: min(width, len(row.replay)) - 1])
        req = row.req
        if (
            not settings.get("YUNSHU_JUMP_FORWARD")
            or req.guide is None
            or row.force
            or req.budget is not None
            or (req.processors and not windowable(req.processors))
            or (req.sampling is not None and row.keyed is None)
        ):
            return []
        limit = min(width - 1, req.max_tokens - row.generated - 1)
        try:
            forced = forced_tokens(
                req.guide, limit, self.stop_tokens, before_boundary=True
            )
        except GrammarDeadEndError:
            # Lookahead is speculative. Only _draw's committed-position mask
            # may fault the live request; a future dead end retains serial emission.
            return []
        if not forced:
            return []
        engagement.count("jump_forward")
        # A formerly plain row now applies processors to every window position. Its
        # penalty already holds the serial committed counts; _emit commits only fed tokens.
        if generic_processors(req.processors, True, bool(req.logprobs)):
            row.generic = True
            row.penalty = next(
                (p for p in req.processors if hasattr(p, "window_row")), None
            )
        row.forced_windows += 1
        if row.forced_windows == 1:
            logger.info(
                "Round driver forced window engaged: %d tokens", len(forced) + 1
            )
        return forced

    def _draft(
        self,
        rows: list[_Row],
        heads: mx.array,
        first: mx.array | None = None,
        sync: bool = False,
    ) -> None:
        """Queue the next window's drafts for ``rows``. The chain is submitted
        to the GPU here (async) and the caller returns to build the next
        step's graph while it runs; ``sync`` (or every 16th call, to keep the
        chain's cost measured) waits for it."""
        assert self.head is not None
        depths = self._depths(rows)
        drafted_at = time.perf_counter()
        runs: dict[int, list[int]] = {}
        if self.copy_rows is not None:
            # the head absorbs every committed window position either way (early absorb), so a copy round needs no
            # head bookkeeping: the head skips these rows. rows x window stays within the head's fused pack
            pack = getattr(
                self.head, "pack_rows", LANE_ROWS
            )  # rows one fused verify pack keeps row-invariant
            cap = max(0, pack // max(1, len(self.head.rows), len(rows)) - 1)
            runs = {
                b: run
                for b, r in enumerate(rows)
                if (run := self.copy_rows.propose(r, cap))
            }
            for b in runs:
                depths[b] = 0
        drafts = self.head.draft(rows, heads, depths, first)
        deepest = max(
            depths, default=0
        )  # the chain the head ran: a copied run adds no head steps to the cost
        for b, run in runs.items():
            drafts[b] = mx.array(run, dtype=mx.int32)
            depths[b] = len(run)
        self.copied_rows = frozenset(runs)
        for b, r in enumerate(rows):
            r.copy_run = b in runs
        for r, d, n in zip(rows, drafts, depths, strict=True):
            r.draft_dev, r.nd, r.drafts = d, n, []
            self.drafted += n
        self._chain_deep = 0
        if deepest:
            self._calls += 1
            live = [d for d, n in zip(drafts, depths, strict=True) if n]
            if sync or self._calls % 16 == 1:
                mx.eval(*live, *self.head.slots.arrays())
                ms = (time.perf_counter() - drafted_at) * 1e3 / deepest
                self.chain_ms = (
                    ms
                    if not self.chain_ms
                    else self.chain_ms + ACCEPT_EMA * (ms - self.chain_ms)
                )
            else:
                mx.async_eval(*live, *self.head.slots.arrays())
                self._chain_deep = deepest
        self._chain_t = time.perf_counter()

    def _fault_row(
        self, row: _Row, token: int, error: BaseException, out: list
    ) -> None:
        """End ``row`` with ``error`` on the event of ``token``: the driver drops it as a finished row (the runner's
        ``remove`` then finds nothing) and stores nothing of its reply."""
        row.finished = row.faulted = True
        out.append(Event(row.req.handle, token, fault=error))

    def _emit(self, row: _Row, committed: list[int], extra, out: list) -> int:
        """``_emit_row``, or for a row that runs its reply tokens again after a failed step: go past them."""
        if NONFINITE_TOKEN in committed:
            row.quarantined = True
            if row.apc is not None:
                quarantine = getattr(row.apc, "quarantine", None)
                if quarantine is not None:
                    quarantine()
            from ..blocks import window_store as win

            win.invalidate(row.window_keys)
            replay.invalidate(row.replay_key)
            row.generated += 1
            self._fault_row(
                row,
                0,
                RuntimeError(
                    "Model produced non-finite logits; request cache discarded"
                ),
                out,
            )
            return 1
        if row.replay:
            n = len(committed)
            row.pending, row.replay = row.replay[n - 1], row.replay[n:]
            row.drafts, row.draft_dev, row.nd = [], None, 0
            row.replayed = True
            return n
        if extra is not None:
            mx.eval(
                extra
            )  # a report that cannot be evaluated must not fail in the middle of a token
        row.force_drawn, row.miro_was = [], None
        # the draw of a queued next step is not out with this token
        row.key_sent = row.key_draws - (row.ahead is not None)
        mark = len(out)
        try:
            used = self._emit_row(row, committed, extra, out)
            if getattr(row.speech_tap, "generated", False):
                row.speech_tap.accept(max(0, row.generated - 1))
            return used
        finally:
            if len(out) > mark:
                self._emitted += out[mark:]
                row.replayed = False
                self.recovery.sent(row)

    def _emit_row(self, row: _Row, committed: list[int], extra, out: list) -> int:
        """Emit ``committed`` in order until a stop, the length limit or the
        thinking budget cuts it; returns how many tokens were kept."""

        def report(token: int, one) -> dict | None:
            if one is None:
                return None
            lp = {
                "token_id": token,
                "logprob": float(one[0].item()),
                "top_logprobs": [],
            }
            if len(one) > 1:
                lp["top_logprobs"] = [
                    {"token_id": int(t), "logprob": float(v)}
                    for t, v in zip(one[1][0].tolist(), one[2][0].tolist(), strict=True)
                ]
            return lp

        fault = getattr(row, "code_fault", None)
        if fault is not None:
            row.generated += 1
            self._fault_row(row, committed[0], fault, out)
            return 1
        per_row = isinstance(extra, PerRow)
        lp = report(committed[0], extra[0] if per_row else extra)
        row.drafts, row.draft_dev, row.nd = [], None, 0
        before = row.pending
        used = 0
        dead = getattr(row.req.guide, "dead_paths", None)
        for t in committed:
            used += 1
            row.generated += 1
            row.context.append(t)
            guide_cut = False
            if dead and tuple(committed[: used - 1]) in dead:
                # every draft up to a dead end was accepted: this token was drawn from a mask that
                # forbids everything. The request fails at this event, after the tokens in front of it (a stop
                # string they complete ends the reply first). Not on ``guide.fault``: that fails the whole step.
                error = GrammarDeadEndError(
                    "Grammar constraint has no valid next token"
                )
                self._fault_row(row, t, error, out)
                break
            if row.req.guide is not None:
                try:
                    guide_cut = row.req.guide.arms(t)
                    row.req.guide.feed(t)
                    # a forced call the grammar rejects records its fault in ``feed``: it fails at this event too
                    rejected = take_fault(row.req.guide)
                except Exception as exc:  # noqa: BLE001 - one row's constraint, not the step's
                    _row_broke(row, exc)
                    rejected = row.code_fault
                if rejected is not None:
                    self._fault_row(row, t, rejected, out)
                    break
            finish = stopped_by = None
            if t in self.stop_tokens:
                finish = "stop"
            elif row.generated >= row.req.max_tokens:
                finish = "length"
            elif (watch := getattr(row, "repeat", None)) and watch.add(row.context):
                engagement.count("repeat_stop")
                finish, stopped_by = "length", "repeat"
            out.append(
                Event(
                    row.req.handle,
                    t,
                    lp,
                    finish,
                    prompt_logprobs=row.prompt_scores
                    if row.generated == 1 and row.req.prompt_logprobs is not None
                    else None,
                    stopped_by=stopped_by,
                )
            )
            lp = (
                report(committed[used], extra[used])
                if per_row and used < len(committed) and used < len(extra)
                else None
            )
            if finish is not None:
                row.finished = True
                break
            budget = row.req.budget
            if budget is not None:
                budget(t)
                forced = budget.pop_forced_token_id()
                if forced is not None:
                    # the budget writes the next position: later drafts go
                    row.force = [int(forced)]
                    break
            if guide_cut:
                break
        if dead:
            row.req.guide.dead_paths = (
                set()
            )  # that window is consumed: its dead ends say nothing later
        row.pending = committed[used - 1]
        if row.penalty is not None:
            # count what a serial run would have fed: the old pending token and every kept token
            # but the new pending one (``commit_tokens``)
            fed = ([before] if before is not None else []) + committed[: used - 1]
            if fed:
                row.penalty.commit_tokens(fed)
        if (
            self.head is not None
            and self.head.vocab is not None
            and row.drafting
            and len(self.rows) == 1
        ):
            self.head.vocab.learn(committed[:used])
        return used

    # ── drafting policy ──────────────────────────────────────────────────
    def _observe(self, row: _Row, drafted: int, landed: int) -> None:
        self.accepted += landed
        st = getattr(row.req.handle, "stats", None)
        if st is not None:
            st.spec_drafted += drafted
            st.spec_rounds += 1
            st.spec_accepted += landed
            from ..spec_metrics import observe

            observe(st, landed, drafted)
        if (
            row.copy_run
        ):  # a copied run's acceptance says nothing about the head's per-depth rates
            return
        for j in range(drafted):
            self.depth_drafted[j] += 1
            self.depth_landed[j] += int(j < landed)
        for j in range(min(drafted, landed + 1)):
            hit = 1.0 if j < landed else 0.0
            row.rates[j] += ACCEPT_EMA * (hit - row.rates[j])

    def _cost_curve(self, rows: int, mode: str | None = None) -> CostCurve:
        """The step-cost curve of a step with ``rows`` decoding rows under verify dispatch
        ``mode``: the lone-row curve, or the shared one, per verify path. ``mode`` None (a lone
        row, or a family with no gated verify dispatch) keeps the single curve."""
        return self._costs.setdefault((min(rows, 2), mode), CostCurve())

    def _verify_mode(self, rows: int) -> str | None:
        """The verify dispatch path a step with ``rows`` decoding rows runs, for the cost curve's
        key: the layer's gated path when the step can batch at all (a lone row's verify is the
        per-row loop whatever the gate says — one curve), else None (one curve)."""
        if rows < 2:
            return None
        return cast("str | None", self.layer.verify_path())

    def _depths(self, ready: list[_Row]) -> list[int]:
        """Next step's drafts per ready row (cost-aware allocation over the
        packed rows of the step)."""
        if not ready:
            return []
        fixed = len(self.batch.rows)
        probs = []
        cap = self.max_draft
        if len(self.batch.rows) == 1:
            cap = max(cap, self.solo_draft)
        for r in ready:
            room = min(cap, r.req.max_tokens - r.generated - 1)
            probs.append(chain(r.rates, room) if room > 0 else [])
        engagement.count("cost_aware_depth")  # once per round
        curve = self._cost_curve(fixed, self._verify_mode(fixed))
        # hysteresis: the previous round's pick, only for the same rows (a join or a leave
        # re-rates from scratch). The pick is kept unless another allocation rates better by
        # more than the margin — the greedy re-rates every step and the rates drift, so without
        # it the argmax rotates between near-equal allocations step after step (SPEC-27 lead
        # review 12-15, window 83's served b_c4L depth_hist).
        ids = tuple(id(r) for r in ready)
        prev = (
            self._last_alloc if getattr(self, "_last_alloc_ids", None) == ids else None
        )  # fakes skip __init__
        picked = allocate(fixed, probs, curve, LANE_ROWS, self.chain_ms, prev=prev)
        probe = self._probe_depth(fixed, ready, probs, curve, picked)
        out = probe if probe is not None else picked
        self._last_alloc_ids = ids
        self._last_alloc = list(out)
        return out

    def _probe_depth(
        self, fixed: int, ready: list, probs: list, curve, picked
    ) -> list[int] | None:
        """A window width the cost curve cannot price correctly, run for one round.

        A lone row (``fixed == 1``, one ready row): every ``probe_every`` rounds the least-measured width
        (``probe_width``) — a width priced from its first (compile-inflated) sample would otherwise never be
        tried again, and the row would draft one token a round on a head that lands them — and every
        ``reprobe_every`` rounds the stalest other width (``stale_width``): a trusted width can still hold a
        wrong price (samples taken while another request's prefill shared the GPU), and once priced out it is
        never run again, so nothing corrects it. Only while the row's first draft lands often enough
        (``probe_min_rate``) that a deeper window could pay.

        Several rows (SPEC-25 Part B): the shared curve's keys are packed totals (the sum of the
        rows' window lengths), and the re-probe never reached this
        curve — a total priced during a prefill overlap keeps every row drafting shallow forever.
        Two mechanisms re-run a uniform depth — all rows drafting that width for one round — over
        the keys a uniform round at ``fixed`` rows can actually land on (``usable_stale_keys``:
        the key divisible by the row count, the depth within ``max_draft``, the key the current
        pick packs excluded; the retired padded width ``fixed x (1 + deepest)`` names a different
        key on a mixed pick, which on the served A/B's b_c2L cell was the poisoned key itself, so
        the re-probe never re-observed it): the cadence one, every ``reprobe_every`` rounds, only
        while the cell's rates clear ``probe_min_rate``; and the staleness trigger
        (SPEC-27 basin fix), which runs BEFORE that guard and bypasses it — a usable key unsampled
        for ``stale_reprobe_after`` observations is re-priced out of turn, because a cell whose
        rates collapsed below the guard is exactly the cell that can never reach the cadence
        re-probe (window 53's b_c2L: the poisoned key waited 156 rounds; its a_c4: the first
        batched-verify launch compiled into key 8 and the allocator stopped sampling it). A key
        no ready row's room admits is skipped, not fatal. The under-measured-width
        probe stays a lone-row mechanism. A row carrying a
        forced or ngram window runs its own length whatever the pick says; the round still records whatever
        sum it packed (best-effort, like the lone-row probe's one round).
        """
        if not probs or not probs[0]:
            return None
        solo = fixed == 1 and len(ready) == 1
        multi = fixed >= 2 and len(ready) == fixed
        if not solo and not multi:
            return None
        self._probe_calls += 1
        if multi:
            # Staleness-triggered re-probe (SPEC-27 basin fix): the cadence re-probe below is gated
            # by probe_min_rate, so a collapsed cell never reaches it — window 53's b_c2L: both of
            # the two `% reprobe_every` fires died on that guard (rates0 0.408/0.535) and the
            # poisoned key 6 waited 156 rounds (43% of the cell at -13.4% aggregate). Window 53's
            # a_c4 is the same shape with a fresh poison source: the first batched-verify launch
            # compiled into key 8 at +4 ms, the allocator stopped taking uniform picks, and key 8
            # was never re-observed. This trigger runs BEFORE the guard and bypasses it: re-pricing
            # a stale usable key is exactly what a low-rate cell needs — the re-price round is one
            # uniform round, and when its acceptance lands the rates recover and the cell unwinds.
            # Bounded: at most one fire per stale_reprobe_after observations even when a forced or
            # ngram row overrides the round (the round then samples a different key).
            fired = getattr(self, "_stale_reprobe_tick", None)  # fakes skip __init__
            if fired is None or curve.ticks - fired >= stale_reprobe_after:
                depths = self._reprobe_depths(
                    fixed, ready, curve, picked, stale_reprobe_after
                )
                if depths is not None:
                    self._stale_reprobe_tick = curve.ticks
                    return depths
        # Bootstrap (SPEC-27 L2): the shared curve's empty prior costs 1 ms per packed row,
        # so every drafted depth rates below plain ((1 + p) / 2 < 1 for any p < 1) — a fresh
        # curve never tries a window, and with it the only thing that could seed the curve
        # (served concurrency drafts only incidentally: rsi-2's READY-S25 Part B measured a
        # 0.0-0.05 drafted share; the step-0 matrix's warm-seeded probe drafted at depth ~1
        # but oscillated across the boundary). The lone row's probe_width is exactly this job
        # for unmeasured widths; the shared curve never had it (stale_key re-prices held keys
        # only, so an empty curve is invisible to the re-probe). While no window total is
        # measured (no key above the packed plain total), every probe_every rounds run ONE
        # round at uniform depth 1: its step is observed at fixed x 2 through the unchanged
        # gates (cost_skip, COST_WARM_STEPS), the curve learns the first window price, and
        # the allocator prices depth 1 honestly from then on (deeper widths interpolate).
        # The rates guard below does NOT apply here: an unmeasured curve's seed round is the
        # only path to any window price, and a cell whose rates collapsed is exactly the cell
        # that can never reach the guarded cadence re-probe — the staleness trigger's reasoning
        # (SPEC-27 basin fix), extended to seeding. A verify regime the gate declined starts
        # with an unmeasured curve (window 83's served b_c4L: rates frozen under the batched-
        # phase price sat below probe_min_rate, and the guard would have locked the cell at
        # plain forever — no seed round, no re-price, no recovery). The guard still holds for
        # re-pricing held keys (the cadence and staleness paths). Bounded: fires only while
        # unmeasured, only with every batch row ready (the multi gate above), one round per
        # probe_every. A row carrying a forced or ngram window runs its own length whatever
        # this pick says, like the re-probe's round.
        if (
            not solo
            and not any(k > fixed for k in curve.points)
            and not self._probe_calls % probe_every
            and self.max_draft >= 1
            and all(
                min(self.max_draft, r.req.max_tokens - r.generated - 1) >= 1
                for r in ready
            )
        ):
            return [1] * len(ready)
        if any(r.rates[0] < probe_min_rate for r in ready):
            return None
        if self._probe_calls % reprobe_every == 0:
            if solo:
                widths = [1 + d for d in range(1, len(probs[0]) + 1)]
                width = curve.stale_width(widths, picked[0] + 1)
                if width is None or width - 1 == picked[0]:
                    return None
                return [int(width - 1)]
            return self._reprobe_depths(fixed, ready, curve, picked)
        if not solo:
            return None
        if self._probe_calls % probe_every:
            return None
        widths = [1 + d for d in range(1, len(probs[0]) + 1)]
        width = curve.probe_width(widths)
        if width is None or width - 1 == picked[0]:
            return None
        return [int(width - 1)]

    def _reprobe_depths(
        self, fixed: int, ready: list, curve, picked: list, min_staleness: int = 0
    ) -> list[int] | None:
        """One uniform-depth round that re-prices the stalest key a re-probe can actually run.

        ``usable_stale_keys`` filters the keys a uniform round at ``fixed`` rows can never sample
        again (totals below ``fixed`` — ramp-up; depths outside ``1..max_draft``), oldest sample
        first, and skips the key the current pick packs (the step's own coordinate). The
        staleness-triggered path (``min_staleness``) takes only a key unsampled for that many
        observations; the cadence path (0) re-prices any usable stale key. The first key whose
        depth every ready row's room admits wins — a key no row can reach is skipped, not fatal:
        window 53's b_c2L held phantom keys (3, 7, 10, 14 — totals no uniform round at fixed=3
        lands on) older than the poisoned key 6, and the old ``stale_key`` handed back the
        phantom instead, so the re-price never ran while the poison waited 156 rounds."""
        current = fixed + sum(picked)
        for key in curve.usable_stale_keys(fixed, self.max_draft, current):
            if curve.ticks - curve.last.get(key, -1) < min_staleness:
                break  # oldest first: a younger key cannot be stale enough either
            depth = key // fixed - 1
            if any(
                min(self.max_draft, r.req.max_tokens - r.generated - 1) < depth
                for r in ready
            ):
                continue
            return [depth] * len(ready)
        return None


__all__ = ["CHUNK", "Event", "Request", "RoundDriver", "cache_buffers"]
