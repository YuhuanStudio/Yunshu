# Patches upstream mlx-vlm symbols (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Prefix-cache policy for the batch runner: what mlx-vlm's APC stores, keeps and reports.

mlx-vlm's ``APCManager`` keeps *exact checkpoints* for hybrid (GDN) models: a full copy of the
attention KV plus the recurrent state at one token position, reusable only by a prompt that
starts with exactly those tokens. Its defaults are tuned for one conversation:

- two entries in total, and each request stores two (the prompt end and one interval
  boundary), so a second agent session (a subagent, a title request, another terminal) evicts
  the first session's cache and every request re-prefills its whole context;
- the older checkpoints of a growing conversation stay resident although the newest one
  supersedes them, wasting most of the byte budget on stale copies;
- a new session that shares only the system prompt and tool list finds nothing to reuse.

``YunshuAPCManager`` changes that policy and nothing else (hits are the same exact states, so
output is identical to a cold prefill):

- ``max_entries`` is large; the byte budget is the limit;
- a request's checkpoints supersede earlier-request checkpoints that are prefixes of it;
- a checkpoint at the end of the system turn is kept for every distinct head (system prompt +
  tools), so a new session in the same project reuses it;
- every lookup is recorded (tier ``ram`` / ``ssd`` / ``none``, cached tokens, reload time) so
  the API can report cache provenance per request.

Registered in vendor.json (patches: the overridden symbols; the byte-size estimates and the
checkpoint lengths are the upstream ones).
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import mlx_vlm.apc as _upstream_apc
import numpy as np
from mlx_vlm.apc import APCManager, DiskBlockStore
from mlx_vlm.apc import _sequence_hash as _upstream_sequence_hash
from mlx_vlm.apc_coordinator import APCCoordinator

from . import apc_chunks, fallbacks, hit_stages, stop_budget
from . import engagement as _engagement
from .apc.shared_budget import Held
from .exceptions import NonFiniteStateError
from .memory_admission import device_failure
from .prompt_ids import (
    assistant_turn_starts,
    head_boundary_index,
    ids_array,
    semantic_boundary_set,
)
from .stop_budget import CLOSE_FLUSH_SECONDS, DISK_DRAIN_SECONDS
from .token_prefix import starts_with

logger = logging.getLogger(__name__)

# until a real prefill has been observed (conservative: high)
DEFAULT_PREFILL_TPS = 1500.0
# a prompt this long is mostly compute: 0.6 s of fixed cost is 40 % of it at 4400 tokens/s and 10 % at 700
PREFILL_SAMPLE_TOKENS = 4096
# What a conversation may wait because its last tokens were not written when RAM gave it up. The replay in
# scripts/research/apc_write_replay.py (8 conversations, 4 GiB): no bound 387 GiB written and 2,708 tokens computed again
# a turn; 1,024 tokens (Qwen4 at this wait) 724 GiB and 99; everything written 915 GiB and 0.
EVICT_WAIT_S = 0.25
# A synchronous write of a checkpoint RAM cannot hold is weighed at this speed (below every internal Apple SSD).
OVERSIZED_WRITE_BPS = 1e9


class ExactProbe:
    """One pass of ``YunshuAPCManager.probe_exact_snapshot`` (SPEC-130): the RAM tier's matches for one
    prompt, longest first, and what the pass saw so a second question can be answered from it.

    A snapshot is a question about a moment, not a promise: the writer thread adds entries and eviction
    removes them under ``self.lock``, so ``still_current`` is asked before the list answers anything,
    and the restore that follows still checks what it takes."""

    __slots__ = ("count", "seen", "lengths", "rest")

    def __init__(self, count: int, seen: tuple, lengths: tuple, rest: tuple):
        self.count = count  # the tier's size when the pass ran
        # ((key, entry), …) of the whole tier, other salts too: in a full tier a store evicts one entry, so the size
        # alone does not show that one came
        self.seen = seen
        # (tokens, key, cuttable) of the entries that matched the prompt from its first token, longest
        # first: one of them longer than a later question answers with that question floored to a
        # block when its K/V is cuttable, and with nothing when it is not
        self.lengths = lengths
        # the entries that diverged somewhere: their longest common prefix is not a length this list
        # holds, so a later question still compares them — those few, not the whole tier
        self.rest = rest

    def still_current(self, exact_cache) -> bool:
        """True when nothing has been added, replaced or dropped since. An entry's tokens and K/V are never changed in
        place while it is in the tier (adoption takes it out, promotion makes a new one), so identity is enough."""
        if len(exact_cache) != self.count:
            return False
        return all(exact_cache.get(key) is entry for key, entry in self.seen)


def _sequence_hash(token_ids, extra_hash: int, block_size: int) -> int:
    """``mlx_vlm.apc._sequence_hash`` without its per-token ``int(t)`` loop (b9f5305: convert
    the ids to bytes once). Same digest: the upstream builds the same int32 array, just from
    a Python-level copy of every id. Other inputs (mx arrays, generators) take the upstream."""
    if isinstance(token_ids, (list, tuple, np.ndarray)):
        if isinstance(token_ids, np.ndarray):
            # a view of the prompt's int32 array (the lookup converts the prompt once)
            if token_ids.dtype != np.int32:
                token_ids = token_ids.tolist()
            arr = np.asarray(token_ids, dtype=np.int32)
        else:
            try:
                arr = np.asarray(token_ids, dtype=np.int32)
            except (TypeError, ValueError, OverflowError):
                return int(_upstream_sequence_hash(token_ids, extra_hash, block_size))
        if arr.ndim == 1:
            h = hashlib.sha256()
            h.update(int(extra_hash & ((1 << 64) - 1)).to_bytes(8, "little"))
            h.update(int(block_size).to_bytes(4, "little", signed=False))
            h.update(int(arr.size).to_bytes(8, "little", signed=False))
            h.update(arr.tobytes())
            return int.from_bytes(h.digest()[:8], "little", signed=True)
    return int(_upstream_sequence_hash(token_ids, extra_hash, block_size))


_CANONICAL_LOOKUP: contextvars.ContextVar[
    tuple[int, int, int, int, frozenset[int], int] | None
] = contextvars.ContextVar("yunshu_canonical_apc_lookup", default=None)

GIB = 1 << 30

_RESTORE_STORAGE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "yunshu_apc_restore_storage", default=True
)

_MEDIA_COST: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "yunshu_media_restore_cost", default=False
)

# ``APCManager``'s clone of a prompt cache (restoring a checkpoint, storing one) differs
# from upstream in two ways, both pure scheduling of the same copies:
# - ``store_exact_cache`` clones the cache it is given, so a checkpoint that is already a
#   private snapshot (the runner's deferred captures) was copied twice and both copies were
#   live until the call returned. While ``_OWNED_SNAPSHOT`` is set the snapshot itself is
#   handed over;
# - the copies of all layers were evaluated at once, so a restore held the source, the
#   copy and the capacity-padded copy of every layer together (3x the cache at its peak).
#   They are evaluated a few layers at a time, so only a few layers' intermediates exist.
# Set while a checkpoint is being admitted: the disk's ``flush()`` (upstream joins the writer queue
# at the start of every store) is then a no-op, so a store never waits for a queued file's write.
_ADMISSION: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "yunshu_apc_admission", default=False
)
_OWNED_SNAPSHOT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "yunshu_apc_owned_snapshot", default=False
)
# Set while a reference checkpoint is stored: its bytes are the row's own buffers, already allocated (and counted in the live
# cache), so admitting it asks the host for no new allocation (_make_room's headroom check counts none), only for room under the
# APC byte budget.
_NO_ALLOCATION: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "yunshu_apc_no_allocation", default=False
)
CLONE_EVAL_BYTES = 512 << 20


# Native safetensors loading avoids Python bytes -> memoryview -> MLX copies for
# every tensor. The upstream cache decoder still validates/rebuilds all classes;
# the context limits this reader to one exact-cache file on the calling thread.
def _install_exact_disk_reader() -> contextvars.ContextVar[tuple | None]:
    original = _upstream_apc._read_safetensors_tensor
    if getattr(original, "_yunshu_native_exact", False):
        return cast(
            "contextvars.ContextVar[tuple | None]", original._yunshu_exact_arrays
        )

    # The upstream function is process-wide. Both package spellings (and any
    # module reload) must enter the very same scope as the installed reader.
    arrays_scope: contextvars.ContextVar[tuple | None] = contextvars.ContextVar(
        "yunshu_apc_exact_disk_arrays", default=None
    )

    def read(path, data_start, entry):
        scope = arrays_scope.get()
        if scope is not None and str(path) == scope[0] and data_start == scope[1]:
            key = (
                tuple(entry.get("data_offsets", ())),
                tuple(entry.get("shape", ())),
                entry.get("dtype"),
            )
            if key in scope[2]:
                return scope[2][key]
        return original(path, data_start, entry)

    read._yunshu_native_exact = True  # type: ignore[attr-defined]
    read._yunshu_exact_arrays = arrays_scope  # type: ignore[attr-defined]
    _upstream_apc._read_safetensors_tensor = read
    return arrays_scope


_EXACT_DISK_ARRAYS = _install_exact_disk_reader()
# Set while a chunked checkpoint (apc_chunks) is restored: (path, parsed header with the full-length entries). The upstream
# decoder then sees each per-token array at its full length, and the reader above serves the concatenated chunks + tail.
_LOGICAL_HEADER: contextvars.ContextVar[tuple | None] = contextvars.ContextVar(
    "yunshu_apc_logical_header", default=None
)
# Set (to ``[loaded bytes or None]``) for the duration of a prefix lookup. Upstream admits an SSD restore with
# ``_make_room(2 * restore_bytes)`` before loading and ``_make_room(2 * expanded_bytes)`` after: the load plus the
# reserve copy to the prompt's capacity (KVCache.prefix_cache_reserve concatenates zeros), all entries evaluated at once.
# Here the reserve runs one entry at a time, so the peak is the checkpoint once plus one entry, and after the load only
# the growth past the loaded bytes is new. Production 12-11: every 660-690K-token Qwen4 turn failed the second check
# (35.6 GiB asked with 26 free, the checkpoint already loaded) and re-prefilled cold, 400-490 s each.
# A lookup at least this long waits for the SSD handoffs its hit can actually use before it runs
# (YunshuAPCManager._lookup_exact_cache, SPEC-65b Q1 -- scoped, not the whole writer queue): below
# it a cold prefill is cheaper than a writer wait that holds the MLX thread.
HANDOFF_WAIT_MIN_TOKENS = 32768
# The bound on that wait: the useful production waits ran 0.3-4.0 s (a deep checkpoint's file at
# SSD speed); past this the lookup proceeds with what is findable now instead of freezing every
# streaming row for a file that may not land (the unbounded join is what put 2.3-4.0 s stalls --
# and a 35.8 s lookup -- on the driver thread). SPEC-66 folds the queued-prefix wait into the
# same bound: one wait, this bound (lead 08:4x).
HANDOFF_WAIT_MAX_S = 15.0
# SPEC-66 eviction guard, SPEC-67 B2 activity semantics (lead 15:0x): a conversation's newest
# non-fork checkpoint (tip) stays protected from budget eviction while the conversation is
# ACTIVE — the bound is YUNSHU_APC_CONVERSATION_IDLE_S (default 30 min; refreshed by its last
# store or last exact serve), SGLang's lock_ref model: a live conversation's tip is protected
# by conversation activity, not store freshness. "The newest checkpoint of a conversation
# active in the last minutes must be the LAST thing evicted, not the first" (lead 02:4x) —
# the post-deploy turn gaps (3-17 min, serve_log 12-20) aged tips out of the old 120 s
# freshness window and left them on the SSD tier with 30-46 s admission holds. Under memory
# pressure protected tips are still released before admission refuses anyone: budget eviction
# takes unprotected entries first, falls back to the shortest when everything is protected (so
# does shed: both pop through ``ObservedCache``) — a tip's arrays go write-behind to SSD (recoverable, not lost).
_FRESH_TIPS_MAX = 64
# SPEC-67 Stage A: a request the memory gate holds logs one admission diagnostic when its
# prompt is at least this long — the symptom (held long turns) lives at this scale, and the
# scan (RAM grid, observation tail, SSD index, writer queue) stays off short-request paths.
ADMISSION_DIAG_MIN_TOKENS = 100_000
#: seconds spent in each phase of one SSD-tier lookup (load, reserve pad, storage clone), logged once per lookup
_LOOKUP_PHASES: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "yunshu_apc_lookup_phases", default=None
)


#: set while a background request's row works on the cache: it uses the cache like any row, but nothing it stores is
#: protected as a live conversation's tip, and it never takes a protected tip away from the conversation that owns it
_BACKGROUND: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "yunshu_apc_background", default=False
)


def on_background_row() -> bool:
    return _BACKGROUND.get()


@contextlib.contextmanager
def background_row(on: bool = True):
    token = _BACKGROUND.set(on)
    try:
        yield
    finally:
        _BACKGROUND.reset(token)


@contextlib.contextmanager
def _phase(name: str):
    acc = _LOOKUP_PHASES.get()
    if acc is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        acc[name] = acc.get(name, 0.0) + time.perf_counter() - t0


# Bytes of finished restore tickets the running lookup is about to take over: their arrays are allocated already, so the
# lookup's own memory admission (``_make_room(2 * restore_bytes)``, written for a restore that has allocated nothing) must
# not count them as used.
_PREPAID: contextvars.ContextVar[int] = contextvars.ContextVar(
    "yunshu_apc_prepaid", default=0
)
_RAM_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "apc_ram_only", default=False
)


def disk_reads_allowed() -> bool:
    return not _RAM_ONLY.get()


@contextlib.contextmanager
def ram_only(enabled: bool = True):
    """Request-scoped refusal of SSD reads; RAM lookup and later cache writes remain enabled."""
    token = _RAM_ONLY.set(enabled)
    try:
        yield
    finally:
        _RAM_ONLY.reset(token)


_DISK_RESTORE: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "yunshu_apc_disk_restore", default=None
)


def _reserve_one_entry_at_a_time() -> None:
    """Inside a prefix lookup, evaluate each entry's reserve copy at once (its loaded buffers are then released before the
    next entry is copied) instead of collecting every entry's copy for one evaluation. Same values; outside a lookup the
    upstream function runs unchanged."""
    original = _upstream_apc.reserve_checkpoint_capacity
    if getattr(original, "_yunshu_one_at_a_time", False):
        return

    def reserve(cache, *, min_capacity_tokens, eval_targets=None):
        if _DISK_RESTORE.get() is None or eval_targets is None:
            return original(
                cache,
                min_capacity_tokens=min_capacity_tokens,
                eval_targets=eval_targets,
            )
        import mlx.core as mx

        own: list = []
        with _phase("pad"):
            original(cache, min_capacity_tokens=min_capacity_tokens, eval_targets=own)
            if own:
                mx.eval(own)
        return None

    reserve._yunshu_one_at_a_time = True  # type: ignore[attr-defined]
    _upstream_apc.reserve_checkpoint_capacity = reserve


_reserve_one_entry_at_a_time()


def _restore_kv(c, min_capacity_tokens, targets):
    """Copy a stored K/V checkpoint into a fresh cache with room for ``min_capacity_tokens``.

    Upstream copies the rows into a fresh buffer and then pads that copy (concatenate with
    zeros) into a second one; when the request needs more capacity than the checkpoint
    holds (always, for a follow-up turn) the prefix is written twice. Here the rows are
    read once and written once into the padded buffer: same values, same zero padding,
    same capacity (rounded up to ``step`` from the larger of rows and the request).
    """
    import mlx.core as mx
    from mlx_vlm.models.cache import KVCache

    rows = int(c.offset)
    out = KVCache()
    capacity = max(rows, int(min_capacity_tokens))
    if out.step > 0:
        capacity = ((capacity + out.step - 1) // out.step) * out.step
    pad = capacity - rows

    def build(a):
        from .kernels.buffer_cache import take_restore_buffer

        dst = take_restore_buffer(a, capacity) if _RESTORE_STORAGE.get() else None
        if dst is not None:
            dst[..., :rows, :] = a[..., :rows, :]
            # rows past the padded capacity are never read (the cache returns [:offset])
            dst[..., rows:capacity, :] = 0
            return dst
        part = a[..., :rows, :]
        if pad <= 0:
            return mx.contiguous(mx.array(part, dtype=part.dtype))
        zeros = mx.zeros((*part.shape[:2], pad, part.shape[3]), dtype=part.dtype)
        return mx.concatenate([part, zeros], axis=2)

    out.keys, out.values = build(c.keys), build(c.values)
    out.offset = rows
    targets += [out.keys, out.values]
    return out


def _indexer_targets(c) -> list:
    import mlx.core as mx

    return [
        a
        for a in (
            getattr(c, "_index_keys", None),
            getattr(c, "_index_position_ids", None),
            getattr(c, "index_block_keys", None),
        )
        if isinstance(a, mx.array)
    ]


def _index_block_rates(prompt_cache, arrays) -> dict[str, int]:
    """``{array name: tokens per row}`` for the arrays a cache declares as running slower than the tokens: Qwen4's
    quarter-resolution index blocks, one row per ``index_block_ratio`` tokens.

    The rate comes from the cache object, never from a length. At ``n = 32768`` a block array has ``n // 4`` rows and
    so does a fixed-size recurrent state array (``c0_s0``: 8192 rows), so a rule that read the shape would cut and
    share that state across checkpoints of different lengths. Only an array that *is* a cache's own
    ``index_block_keys`` counts, and a name declared twice with different rates counts as nothing: the array is then
    written whole, as before."""
    out: dict[str, int] = {}
    for c in prompt_cache:
        blocks = getattr(c, "index_block_keys", None)
        ratio = getattr(c, "index_block_ratio", None)
        if blocks is None or ratio is None:
            continue
        rate = int(ratio)
        if rate < 2:
            continue
        for name, a in arrays.items():
            if a is blocks:
                if out.setdefault(name, rate) != rate:
                    return {}
    return out


def _declared_rates(prompt_cache, arrays, n_tokens: int) -> dict[str, tuple[int, int]]:
    """The per-token arrays that run at their own row rate and that chunk borders can cut: ``{name: (tokens per row,
    rows)}``, empty for a checkpoint without one. A rate a chunk would end inside (``CHUNK_TOKENS`` not a multiple of
    it) is dropped, and with it the array goes back to being written whole. A checkpoint length the rate does not
    divide is not a reason to: the chunks take whole rows and the rows past the last border stay in this file. Only a
    length whose rows end exactly on a chunk border is (``apc_chunks.block_rates``: its tail would be empty)."""
    declared = _index_block_rates(prompt_cache, arrays)
    if not declared:
        return {}
    chunkable = {
        name: rate
        for name, rate in declared.items()
        if apc_chunks.chunk_rows(apc_chunks.CHUNK_TOKENS, rate) is not None
    }
    return apc_chunks.block_rates(arrays, n_tokens, chunkable)


def _install_owned_snapshot_clone() -> None:
    current = _upstream_apc._clone_prompt_cache_for_apc
    if getattr(current, "_yunshu_owned_snapshot", False):
        return
    clone_entry = getattr(_upstream_apc, "_clone_cache_entry_for_apc", None)

    def clone(prompt_cache, *, min_capacity_tokens=None):
        with _phase(
            "clone_restore" if min_capacity_tokens is not None else "clone_store"
        ):
            out = clone_timed(prompt_cache, min_capacity_tokens=min_capacity_tokens)
            if out and min_capacity_tokens is None:
                # Every store passes here before its entry is in the table. An array that is still lazy is evaluated now: if
                # that fails later, the entry stays and looks evaluated, whatever it holds. The writer thread, which stores
                # postponed entries, cannot evaluate this thread's graph either.
                import mlx.core as mx

                mx.eval([a for c in out for a in _arrays_of(c)])
            return out

    def clone_timed(prompt_cache, *, min_capacity_tokens=None):
        if _OWNED_SNAPSHOT.get():
            return list(prompt_cache)
        if clone_entry is None:
            return current(prompt_cache, min_capacity_tokens=min_capacity_tokens)
        import mlx.core as mx
        from mlx_vlm.models.cache import KVCache

        out, targets = [], []
        for c in prompt_cache:
            if (
                min_capacity_tokens is not None
                and type(c) is KVCache
                and c.keys is not None
                and c.values is not None
                and c.keys.shape[-2] >= c.offset > 0
                and c.values.shape[-2] >= c.offset
            ):
                copied = _restore_kv(c, min_capacity_tokens, targets)
            else:
                copied = clone_entry(
                    c, min_capacity_tokens=min_capacity_tokens, eval_targets=targets
                )
            if copied is None:
                return None
            out.append(copied)
            if sum(t.nbytes for t in targets) >= CLONE_EVAL_BYTES:
                mx.eval(targets)
                targets.clear()
        if targets:
            mx.eval(targets)
        return out

    clone._yunshu_owned_snapshot = True  # type: ignore[attr-defined]
    clone._upstream = current  # type: ignore[attr-defined]
    _upstream_apc._clone_prompt_cache_for_apc = clone


_install_owned_snapshot_clone()

# Request-generation bookkeeping (_born) is trimmed past this many entries, keeping the newest.
_BORN_MAX = 20000
# SPEC-66: restore generations (_restore_births) — a bounded record of "this process restored this
# checkpoint at generation G", separate from the store birth so a restore never re-births an old
# entry into supersede protection. Restores are far rarer than stores; 1024 keys bound the map.
_RESTORE_BIRTHS_MAX = 1024
# An atom-grid layer's cold prefill also ends a forward one guard token before the prompt's end (a "tail cut") when the
# prompt runs at least this many tokens past its last grid point: a resent prompt then restores everything but its
# last token instead of re-prefilling the partial atom (0.62 s at 30K, 0.25 s at 1K on Qwen2.5-7B). Shorter partial
# atoms re-prefill in a few decode steps, so a cold prompt does not pay the extra single-token forward for them.
TAIL_CUT_MIN_TOKENS = 256
_TAIL_CUTS_MAX = 256
# Interior fork points: a prefill also stores up to FORK_MAX_POINTS checkpoints below the prompt's tips (multiples of one spacing, at least
# FORK_MIN_SPACING tokens apart), so a prompt edited at position p restores the nearest stored point at or below p instead of re-prefilling it all
# (agentic edits and compaction rewrite the middle of the context). Each is a view of the tip's K/V rows plus one recurrent state; none is spilled to the SSD.
FORK_MAX_POINTS = 8
FORK_MIN_SPACING = 8192
_FORK_CUTS_MAX = 4096
# One prompt's fork points may cost about this many bytes of recurrent state (a fork point is a view of the tip's K/V rows plus its own state, hundreds of
# MiB on Flash-Next and 27B): the number of points is capped by it, the spacing growing instead. Until a state size is measured, assume the larger one.
FORK_STATE_BUDGET = 1 << 30
FORK_STATE_ASSUMED = 160 << 20
_BORN_KEEP_GENERATIONS = 5000
# Entry-count cap: the byte budget decides, this only bounds bookkeeping. 16 evicted a warm 8K checkpoint after a dozen small requests
# (every decode sample and cold prompt stores one or two), with the 32 GiB budget nearly empty (fv2-aa 27B, Flash-Next: cached_tokens=0).
MAX_ENTRIES = 256
ENTRY_HITS_MAX = 4096  # bound of the per-entry hit side table (accounting only)
# What the OS, activations and the live decode KV need, as a share of the machine, between
# these bounds (8 / 16 GB machines: 4 GiB, 32 GB: 8, 64 GB and up: 16).
_RESERVE_SHARE = 0.25
_RESERVE_MIN_GIB = 4.0
_RESERVE_MAX_GIB = 16.0
# The cache never takes more than this share of the machine, whatever is left over.
_MAX_SHARE = 0.25
# Under this the cache is not worth its footprint (about 8K tokens of a 27B checkpoint).
_MIN_GIB = 1.0
# Memory first (user gate, measured on Qwen4-35B-A3B: 32K cold peak 54.4 -> 40.9 GB with 1 GiB, warm 32K TTFT +23 ms
# from the SSD tier): the RAM tier is a hot cache over the SSD tier, not the store.
_MAX_GIB = 1.0


# Without a usable SSD tier (switched off, or the volume under its free-space reserve) the RAM tier is
# the only place a checkpoint can live: a 1 GiB hot tier would drop every long agent session (a 27B 40K-
# token checkpoint is ~5 GiB), so the budget returns to the pre-memory-first ceiling.
_MAX_GIB_NO_SSD = 32.0
# an SSD tier with less room than this left under its reserve cannot hold a long-session checkpoint
_SSD_MIN_ROOM_GIB = 8.0


def auto_memory_gb(
    total_bytes: int, weights_bytes: int, ssd_tier: bool = True
) -> float:
    """Default APC RAM budget in GiB: half of what is left after the weights and the OS /
    activation reserve, at most a quarter of the machine and 1 GiB; 0 (cache off) when less
    than 1 GiB would be left to it, so a small machine never gives away memory the model
    needs (128 GB + 16 GB model: 1; 64 GB: 1; 32 GB: 1; 16 GB with 16 GB of weights or an
    8 GB machine with a 4 GB model: 0)."""
    total = total_bytes / GIB
    reserve = min(_RESERVE_MAX_GIB, max(_RESERVE_MIN_GIB, _RESERVE_SHARE * total))
    free = total - weights_bytes / GIB - reserve
    budget = min(
        _MAX_GIB if ssd_tier else _MAX_GIB_NO_SSD, _MAX_SHARE * total, 0.5 * free
    )
    return float(budget) if budget >= _MIN_GIB else 0.0


def total_memory_bytes() -> int:
    import os

    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _is_transient_load_error(e: BaseException) -> bool:
    """A failure that says nothing about the file: out of memory, an interrupted or exhausted
    system call, an MLX allocation failure. The checkpoint stays; the lookup goes cold."""
    import errno

    if isinstance(e, MemoryError):
        return True
    if isinstance(e, OSError):
        return e.errno in {
            errno.ENOMEM,
            errno.EINTR,
            errno.EAGAIN,
            errno.EMFILE,
            errno.ENFILE,
            errno.ENOSPC,
            errno.EBUSY,
        }
    if isinstance(e, RuntimeError):
        text = str(e).lower()
        # Metal reports an exhausted GPU as "Insufficient Memory (...OutOfMemory)", which says nothing
        # about the file either
        return (
            "allocat" in text
            or "out of memory" in text
            or "insufficient memory" in text
            or "outofmemory" in text
            or "gpu timeout error" in text
        )
    return False


def check_loaded_cache(
    token_ids,
    prompt_cache,
    template=None,
    kv_heads=None,
    head_dim=None,
    head_layers=0,
):
    """Structural check of an exact checkpoint read back from disk; True when it is consistent with the live model.

    The checks live in ``apc_cache_check`` (structure from the cache objects; the engine's validator also learns each layer's
    geometry from live caches). ``kv_heads`` / ``head_dim`` are optional explicit pins on every attention layer, for a caller
    that knows the geometry; the engine passes none. ``head_layers``: the MTP head's layer count (the drafting checkpoints
    carry the head's KV after the target's layers)."""
    from . import apc_cache_check

    why = apc_cache_check.check(
        token_ids, prompt_cache, template, None, head_layers
    ) or apc_cache_check.pin_problem(prompt_cache, kv_heads, head_dim)
    check_loaded_cache.last_reason = why  # what the SSD tier logs when it drops a file
    return why is None


check_loaded_cache.last_reason = None  # type: ignore[attr-defined]  # function attribute


def _compact(tokens) -> np.ndarray:
    """Token ids as int32 (4 bytes each; a tuple of Python ints costs about 36)."""
    if isinstance(tokens, np.ndarray) and tokens.dtype == np.int32:
        return tokens
    return np.fromiter(tokens, dtype=np.int32)


def _tokens_from_header(text: str) -> np.ndarray:
    """The int32 token list of a checkpoint header's comma-separated ``token_ids`` (C parse: 3.6 ms for 360K tokens, 20 ms through
    ``int()`` per item; the first lookup after a restart parses every stored checkpoint's list)."""
    if not text:
        return np.zeros(0, dtype=np.int32)
    return np.fromstring(text, dtype=np.int32, sep=",")


def _match_len(prompt, stored, max_len, block_size, trimmable) -> int:
    """Upstream ``_checkpoint_match_len`` on int32 arrays: the whole checkpoint when it is a prefix of the prompt within
    ``max_len``; else, for a trimmable one, the complete blocks before the first difference."""
    n = len(stored)
    if n <= max_len and np.array_equal(prompt[:n], stored):
        return n
    if not trimmable:
        return 0
    m = min(max_len, n)
    diff = np.flatnonzero(prompt[:m] != stored[:m])
    first = int(diff[0]) if diff.size else m
    return int((first // block_size) * block_size)


def _prefix_id(tokens) -> tuple[int, int]:
    """(length, hash) of a token prefix: a head is these exact tokens, not any checkpoint of that length."""
    t = tuple(map(int, tokens))
    return len(t), hash(t)


def _first_mismatch(a, b) -> int:
    """The raw first index where two token sequences differ (SPEC-66 Stage A: the miss POSITION,
    not only the hit length); ``min(len(a), len(b))`` when one is a prefix of the other."""
    m = min(len(a), len(b))
    diff = np.flatnonzero(a[:m] != b[:m])
    return int(diff[0]) if diff.size else m


def _ids_window(tokens, n: int, half: int = 16) -> list[int]:
    """ids[n-half:n+half] as plain ints: the log carries the tokens around a mismatch so the
    position can be decoded against the chat template without re-running the request."""
    lo = max(0, n - half)
    return [int(x) for x in tokens[lo : n + half]]


def _fsync_file_and_dir(path) -> None:
    """Make a just-written checkpoint durable before the write counts as done (upstream renames the temp file without
    an fsync: after a power loss the name can survive with unwritten data pages behind a valid header). The file is
    synced, then its directory entry. Best effort: a filesystem that refuses fsync leaves the write as it was."""
    for target, flags in ((path, os.O_RDONLY), (path.parent, os.O_RDONLY)):
        try:
            fd = os.open(target, flags)
        except OSError:
            continue
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)


class _ChunkMissingError(Exception):
    """A chunk file a checkpoint references is not on the disk."""

    def __init__(self, cid: str) -> None:
        super().__init__(cid)
        self.cid = cid


class _ChunkSpaceRefusedError(Exception):
    """A chunked write's next new file would eat into the disk reserve: the checkpoint is not saved."""


COMING_MAX_S = 10.0


@dataclass(frozen=True)
class _QuarantineSnapshot(_upstream_apc._DiskExactCacheSnapshot):
    write_epoch: int = 0


class SpillDiskStore(DiskBlockStore):
    """SSD tier that receives a checkpoint when RAM evicts it, not when it is stored.

    Upstream writes every checkpoint through to disk as it is stored: a growing agent
    conversation then writes its whole context (gigabytes) after every request, tens of
    terabytes a day of SSD wear for one busy session. Here a checkpoint that stays in RAM is
    never written; one that RAM evicts is (unless a newer checkpoint of the same
    conversation superseded it), so the SSD holds what RAM had to give up and the cache
    survives a restart (``YunshuAPCManager.close`` writes what is still resident).
    """

    # Set by the engine: ``validator(token_ids, prompt_cache) -> bool`` on a loaded
    # checkpoint (see ``check_loaded_cache``). None accepts what the format checks pass.
    validator = None
    # measured on this machine by this process (0: not yet): what a read costs and what prefill computes
    prefill_tps = 0.0
    prefill_observed = False
    eff_bps = 0.0
    # The root's shared DiskBudget (yunshu_engine.apc.disk_budget): global cap across namespaces,
    # free-space reserve, pause after a failed write. None keeps upstream's per-namespace cap.
    budget = None
    _disk_bytes: int  # kept by the write and evict paths
    # apc_chunks.ChunkRefs once enable_chunks() ran: checkpoints of at least two chunk ranges keep their full per-token
    # ranges in shared, content-addressed chunk files (None: every checkpoint is one file, as upstream writes it)
    _chunks: Any = None
    # Published exact-checkpoint/chunk bytes in this store's lifetime. Includes
    # complete chunks from a write whose later file failed, not torn temp files.
    written_bytes = 0
    last_write_deferred_gap: int | None = None

    def _quarantine_state(self):
        return self.__dict__.setdefault("_quarantines", (threading.RLock(), {}, set()))

    def _quarantine_marker(self, key):
        # The key lives in the name: an interrupted zero-byte marker creation
        # cannot leave a truncated key that forgets a disconnected lower tier.
        return self.dir / f"quarantine_{int(key):016x}.key"

    def _rebuild_index(self):
        # Keep the key until a healthy publication replaces it. A lower tier
        # may be disconnected now and return after this process starts.
        for marker in self.dir.glob("quarantine_*.key"):
            try:
                key = int(marker.stem.removeprefix("quarantine_"), 16)
            except ValueError:
                continue
            self._shard_path(self._exact_id_for(key)).unlink(missing_ok=True)
            _lock, epochs, invalid = self._quarantine_state()
            epochs[key] = epochs.get(key, 0) + 1
            invalid.add(key)
        return super()._rebuild_index()

    def _purge_exact_file(self, key):
        path = self._shard_path(self._exact_id_for(int(key)))
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        self._drop_index_for_path(path)
        unlink = getattr(self, "_unlink_when_free", None)
        if unlink is None:
            path.unlink(missing_ok=True)
        else:
            unlink(path)
        self._disk_bytes = max(0, self._disk_bytes - size)
        if self._chunks is not None:
            self._delete_chunks(self._chunks.drop(path))
        if self.budget is not None:
            self.budget.forget(path)

    def invalidate_exact(self, keys):
        """Quarantine only these keys, including queued and active publications.

        No writer join: its generation check removes an active write on completion.
        The tiny durable marker also prevents resurrection after a process restart.
        """
        keys = set(keys)
        lock, epochs, invalid = self._quarantine_state()
        with lock:
            for key in keys:
                epochs[key] = epochs.get(key, 0) + 1
                invalid.add(key)
                path = self._shard_path(self._exact_id_for(int(key)))
                path.parent.mkdir(parents=True, exist_ok=True)
                self._quarantine_marker(key).touch()
                self._purge_exact_file(key)
            self._serve_pop(keys)
        # Remove queued payloads under the queue's own mutex; the worker may
        # already own one, which is rejected before/after its write below.
        cancelled = []
        q = self._q
        with q.mutex:
            kept = collections.deque()
            while q.queue:
                item = q.queue.popleft()
                if item is not None and keys.intersection(item[1]):
                    cancelled.append(item)
                else:
                    kept.append(item)
            q.queue.extend(kept)
            q.not_full.notify_all()
        for _shard, hashes, _payload, ev, size in cancelled:
            with self._pending_lock:
                self._pending_bytes -= size
            self._finish_write(hashes, ev)
            q.task_done()

    def _count_written(self, size: int) -> None:
        lock = self.__dict__.setdefault("_written_bytes_lock", threading.Lock())
        with lock:
            self.written_bytes += int(size)
        if size and self.budget is not None:
            self.budget.count_written(size)

    def estimate_append_bytes(
        self, prompt_cache, n: int, previous: int, token_ids=None
    ) -> int:
        """Shape-only estimate for a deferred write; headers and content reuse
        beyond the matching prefix are unknown. No arrays are evaluated or copied.
        ``token_ids`` adds the one part of a chunked file that is not an array: the token list, written as text.
        """
        arrays: dict[str, Any] = {}
        metadata: dict[str, str] = {}
        for i, c in enumerate(prompt_cache):
            if not self._snapshot_exact_cache_entry(c, f"c{i}", arrays, metadata):
                return 0
        if (
            self._chunks is None
            or n < 2 * apc_chunks.CHUNK_TOKENS
            or _upstream_apc._dense_checkpoint_trimmable(prompt_cache, n)
            or any(apc_chunks.st_dtype(a) is None for a in arrays.values())
        ):
            return sum(int(a.nbytes) for a in arrays.values())
        rates = _declared_rates(prompt_cache, arrays, n)
        axes = apc_chunks.seq_axes(arrays, n, rates)
        shared = min(apc_chunks.full_chunks(previous), apc_chunks.full_chunks(n))
        size = 0
        for name, a in arrays.items():
            if name not in axes:
                size += int(a.nbytes)
                continue
            rate, rows = rates.get(name, (1, n))
            # the fraction of the array past the chunks another store already wrote: tokens for a per-token array,
            # rows for one that runs at a rate (its chunks cover S / rate rows each)
            past = (rows if rate > 1 else n) - shared * (
                apc_chunks.CHUNK_TOKENS // rate
            )
            size += int(a.nbytes) * past // (rows if rate > 1 else n)
        if token_ids is not None:
            # the token list is written as text and no array estimate ever counted it: sum(len(str(x))) + n - 1 commas
            # (measured 0.55 MiB of a 240 MiB store at 78,528 tokens; at a tiny checkpoint's dimensions that text was
            # half the file, which is the whole of the gap the chunked-store premise saw)
            size += sum(len(str(int(t))) for t in token_ids) + max(0, n - 1)
        return size

    @property
    def queue_max_bytes(self) -> int:
        """The configured bound, or on the thread inside ``alone_in_queue`` the size of the one oversize entry."""
        own = getattr(self.__dict__.get("_queue_alone"), "size", 0)
        return max(int(self.__dict__.get("_queue_max_configured", 0)), own)

    @queue_max_bytes.setter
    def queue_max_bytes(self, value) -> None:
        self.__dict__["_queue_max_configured"] = int(value)

    @contextlib.contextmanager
    def alone_in_queue(self, size: int):
        """Raise the queue bound for this thread only: another thread's enqueue keeps the configured bound."""
        local = self.__dict__.setdefault("_queue_alone", threading.local())
        local.size = int(size)
        try:
            yield
        finally:
            local.size = 0

    # --- Eviction handoff ---
    # An evicted, not-yet-persisted entry that does not fit the write-behind queue used to be
    # written inline by the evicting (request) thread: multi-GiB deep-context checkpoints
    # stalled their stores 1.1-5.8 s in production ("[make room X ms, of it evicted entries
    # written inline Y ms]", 303 events on 12-09). The handoff queues the entry itself instead
    # (the bound raised for this thread only, covering pending+size), ONE at a time; the writer
    # writes it after the queue drains. RAM holds the entry until the writer finishes it --
    # exactly as long as the inline write would have held it -- and it is active memory, which
    # the headroom reading counts, so the bound is not exceeded. A mark is cleared by _finish_write whether the write succeeded,
    # failed or fell through to inline; a lane-busy eviction falls back to the inline write.

    # --- Bytes on their way out ---
    # An evicted checkpoint the writer has not finished is neither free memory nor a cache entry: it is coming.
    def note_leaving(self, cache_hash: int, size: int) -> None:
        """``cache_hash`` was just evicted: count it while its write is queued or running."""
        with (
            self._in_flight_lock
        ):  # a write that finished has left ``_in_flight`` before it pops its note
            if int(cache_hash) in self._in_flight:
                self.__dict__.setdefault("_leaving", {})[int(cache_hash)] = (
                    int(size),
                    time.monotonic(),
                )

    def coming_bytes(self) -> int:
        """Evicted bytes the writer still holds. One it has held longer than ``COMING_MAX_S`` is not waited for."""
        now = time.monotonic()
        return sum(
            size
            for size, since in list(self.__dict__.get("_leaving", {}).values())
            if now - since < COMING_MAX_S
        )

    def handoff_outstanding_bytes(self) -> int:
        """Bytes of eviction handoffs the writer has not finished yet."""
        state = self.__dict__.get("_handoff")
        if state is None:
            return 0
        lock, marks = state
        with lock:
            return sum(m[0] for m in marks.values())

    def queued_write_count(self) -> int:
        """The writer queue's length (O(1)): the lookup wait gate's second source of in-flight
        writes — the tip's persist is a NORMAL queue write with no handoff mark (SPEC-66 defect
        2, prod 12-20 12:37:47), so ``handoff_outstanding_bytes`` alone let a lookup miss a
        queued tip and serve an older entry."""
        try:
            return int(self._q.qsize())
        except Exception:
            return 0

    def _mark_handoff(self, cache_hash: int, size: int, n_tokens: int = 0) -> None:
        """Mark one handed-off checkpoint: its bytes, its token length and an event every
        completion path sets (``_unmark_finished`` pops the mark -- written, failed, dropped,
        deduplicated -- so the event fires exactly when the file is no longer in flight).
        SPEC-65b Q1: the token length is what scopes a lookup's wait to the files its hit can
        use; the event is what waits for those files instead of the whole writer queue."""
        state = self.__dict__.setdefault("_handoff", (threading.Lock(), {}))
        lock, marks = state
        with lock:
            marks[int(cache_hash)] = (int(size), int(n_tokens), threading.Event())

    def handoff_marks_beyond(
        self, min_tokens: int, exact: int | None = None
    ) -> dict[int, tuple[int, int]]:
        """{cache_hash: (size, n_tokens)} of the in-flight handoffs longer than ``min_tokens``
        (or of exactly ``exact`` -- an exact-boundary lookup can only be served from that file
        when RAM does not hold the boundary itself). Empty when RAM already covers everything
        in flight: the writes then finish behind the hit instead of blocking it."""
        state = self.__dict__.get("_handoff")
        if state is None:
            return {}
        lock, marks = state
        with lock:
            return {
                h: (m[0], m[1])
                for h, m in marks.items()
                if m[1] > min_tokens or (exact is not None and m[1] == exact)
            }

    def wait_handoffs(
        self, hashes, timeout_s: float = HANDOFF_WAIT_MAX_S
    ) -> tuple[float, list[int]]:
        """Wait for the given handoff hashes' writes to finish -- those files only, never the
        whole queue (the join is what froze the driver thread on writes a hit never needed).
        Returns (waited ms, hashes still in flight at the bound)."""
        state = self.__dict__.get("_handoff")
        if state is None:
            return 0.0, []
        lock, marks = state
        t0 = time.perf_counter()
        deadline = time.monotonic() + timeout_s
        with lock:
            waits = [(h, marks[h][2]) for h in hashes if h in marks]
        pending = []
        for h, ev in waits:
            if ev.is_set():
                continue
            remaining = deadline - time.monotonic()
            if remaining > 0:
                ev.wait(remaining)
            if not ev.is_set():
                with lock:
                    # the mark may have been replaced (a re-handoff of the same hash): the
                    # current mark governs; only a hash still marked is outstanding
                    gone = h not in marks
                if not gone:
                    pending.append(h)
        return (time.perf_counter() - t0) * 1000, pending

    def _unmark_finished(self, block_hashes) -> None:
        leaving = self.__dict__.get("_leaving")
        if leaving:
            for h in block_hashes:
                leaving.pop(int(h), None)
        state = self.__dict__.get("_handoff")
        if state is None:
            return
        lock, marks = state
        with lock:
            for h in block_hashes:
                entry = marks.pop(int(h), None)
                if entry is not None:
                    entry[2].set()

    def queued_prefix_writes(
        self, prompt_tokens, extra_hash, min_tokens, max_tokens=None
    ):
        """``(n_tokens, size_bytes, event)`` of the in-flight write-behind writes a lookup can
        still serve — ``queued_useful_writes`` plus each write's byte size (SPEC-67 Stage A:
        the admission diagnostic reports what the in-flight payload holds)."""
        out = []
        try:
            items = list(self._q.queue)
        except Exception:
            return out
        try:
            plen = len(prompt_tokens)
            ceiling = plen if max_tokens is None else min(plen, int(max_tokens))
            prompt = np.asarray(prompt_tokens, dtype=np.int64).reshape(-1)
        except (TypeError, ValueError):
            return out
        for item in items:
            try:
                _shard_id, _hashes, payload, ev, _size = item
            except (ValueError, TypeError):
                continue
            toks = getattr(payload, "token_ids", None)
            if toks is None:
                continue  # a layer-major payload: not an exact-cache checkpoint
            try:
                extra = int(getattr(payload, "extra_hash", 0) or 0)
                n = len(toks)
            except (TypeError, ValueError):
                continue
            if extra != int(extra_hash) or not min_tokens < n <= ceiling:
                continue
            try:
                if not np.array_equal(prompt[:n], np.asarray(toks[:n], dtype=np.int64)):
                    continue
            except (TypeError, ValueError):
                continue
            try:
                size = int(_size)
            except (TypeError, ValueError):
                size = 0
            out.append((n, size, ev))
        return out

    def queued_useful_writes(
        self, prompt_tokens, extra_hash, min_tokens, max_tokens=None
    ):
        """``(n_tokens, event)`` of the in-flight write-behind writes a lookup can still serve.

        SPEC-66: an exact-cache checkpoint whose persist write is still in the writer queue —
        same namespace, longer than ``min_tokens`` (what the RAM tier already covers), within
        ``max_tokens`` (lead 09:5x: a write longer than the lookup's own need cannot serve its
        hit — waiting for it only buys headroom, which is admission's job), and its tokens a
        PREFIX of the prompt (the write it would only wait for is one this prompt extends;
        another conversation's write is not waited for). The tip's persist write is a NORMAL
        queue write with no handoff mark, so the scoped handoff waits never see it, and the
        next turn's probe lands before the multi-GiB file does — every turn falls back to the
        oldest indexed entry. Selection is read-only over the queue snapshot; the events are
        the writer's own (set by ``_finish_write`` on every completion path)."""
        return [
            (n, ev)
            for (n, _size, ev) in self.queued_prefix_writes(
                prompt_tokens, extra_hash, min_tokens, max_tokens
            )
        ]

    def wait_scoped(
        self, handoff_hashes, prefix_targets, timeout_s: float = HANDOFF_WAIT_MAX_S
    ):
        """ONE bounded wait over the union a lookup scoped to itself (lead 08:4x): the
        handoff files' events (SPEC-65b Q1's ``wait_handoffs`` set) plus the queued prefix
        writes' events (SPEC-66). Returns ``(waited ms, still in flight at the bound)``."""
        evs = []
        state = self.__dict__.get("_handoff")
        if state is not None:
            lock, marks = state
            with lock:
                evs += [marks[h][2] for h in handoff_hashes if h in marks]
        evs += [ev for _n, ev in prefix_targets]
        return self.wait_for_writes(evs, timeout_s)

    def wait_for_writes(self, evs, timeout_s: float = HANDOFF_WAIT_MAX_S):
        """Wait for the given write events, bounded: ``(waited ms, still in flight at the
        bound)``. Past the bound the caller proceeds with what is findable now — the bound is
        what keeps the wait from freezing the driver thread on a file that may not land."""
        t0 = time.monotonic()
        deadline = t0 + float(timeout_s)
        for ev in evs:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                ev.wait(remaining)
            except Exception:
                break
        waited_ms = (time.monotonic() - t0) * 1000.0
        still = sum(1 for e in evs if not e.is_set())
        return waited_ms, still

    # --- Serve-from-in-flight (DEFECT-4, prod 12-21 00:17; lead 00:5x) ---
    # A pending write whose key is a prefix of the prompt must never be abandoned for a cold
    # prefill: the 15 s HANDOFF_WAIT_MAX_S bound left a 954112-token write 2.1 s from landing
    # (23818 MiB at ~1.24 GB/s needs 19.2 s) and the 955603-token turn re-prefilled cold (~6.5
    # min). The payload was in memory the whole time -- the owned snapshot is the row's own
    # buffers and the writer only reads them -- so the lookup serves it instead. The registry
    # holds the payloads of the exact-cache writes actually in flight; membership IS the
    # liveness record (_finish_write pops every completion path: queued, inline backpressure,
    # drain-cancelled; the dedup paths never capture).

    def _serve_capture(self, block_hashes, payload) -> None:
        """Record one in-flight exact-cache write's payload for the serve path."""
        toks = getattr(payload, "token_ids", None)
        pc = getattr(payload, "prompt_cache", None)
        if toks is None or pc is None:
            return  # a layer-major payload: not an exact-cache checkpoint
        if _owned_cells(pc) is None:
            return  # it could not be handed to a second holder
        guard, epochs, invalid = self._quarantine_state()
        key = int(block_hashes[0])
        with guard:
            if key in invalid or getattr(payload, "write_epoch", 0) != epochs.get(
                key, 0
            ):
                return
            state = self.__dict__.setdefault("_serve", (threading.Lock(), {}))
            lock, regs = state
            with lock:
                regs[int(block_hashes[0])] = (
                    tuple(map(int, toks)),
                    pc,
                    int(getattr(payload, "extra_hash", 0) or 0),
                )

    def _serve_pop(self, block_hashes) -> None:
        state = self.__dict__.get("_serve")
        if state is None:
            return
        lock, regs = state
        with lock:
            for h in block_hashes:
                regs.pop(int(h), None)

    def in_flight(self) -> bool:
        """A checkpoint is queued or being written."""
        state = self.__dict__.get("_serve")
        return bool(state and state[1])

    def serveable_prefix_write(
        self, prompt_tokens, extra_hash, min_tokens, max_tokens=None
    ):
        """``(n, prompt_cache, cache_hash)`` of the longest in-flight exact write whose tokens are
        a PREFIX of the prompt and whose length is in ``(min_tokens, max_tokens]`` -- the same
        window the scoped wait used, so the serve replaces only what the wait abandoned. The
        borrow contract is the one adoption proved: the arrays were detached and sliced at queue
        time (shapes fixed at n, materialized on the MLX thread); the writer serializes ``[:n]``
        read-only (the chunked path ranges by token_ids length); the caller's restore copies
        ``[0, n)`` into the row's slots and the served cache's first append regrows the row's OWN
        buffer (the detached slice has no spare capacity) -- nothing writes the shared arrays in
        place."""
        state = self.__dict__.get("_serve")
        if state is None:
            return None
        lock, regs = state
        with lock:
            entries = list(regs.items())
        if not entries:
            return None
        try:
            plen = len(prompt_tokens)
            ceiling = plen if max_tokens is None else min(plen, int(max_tokens))
            prompt = np.asarray(prompt_tokens, dtype=np.int64).reshape(-1)
        except (TypeError, ValueError):
            return None
        best = None
        for _h, (toks, pc, extra) in entries:
            n = len(toks)
            if extra != int(extra_hash) or not min_tokens < n <= ceiling:
                continue
            try:
                if not np.array_equal(prompt[:n], np.asarray(toks, dtype=np.int64)):
                    continue
            except (TypeError, ValueError):
                continue
            if best is None or n > best[0]:
                best = (n, pc, _h)
        return best

    def _enqueue_shard(self, shard_id, block_hashes, payload, **kw):
        """Upstream's enqueue, then a handoff mark is cleared when nothing is being written for the entry.

        Upstream returns early, with no ``_finish_write``, when the same file is already on disk (or the hash is already
        in flight), so a mark set before the enqueue (an eviction handoff, an over-budget store) would never clear and
        its bytes would stay outstanding, subtracted from the APC headroom for good. Production 12-12 00:15-00:37: the
        headroom fell 23 -> 6 GiB with 80 GiB free under the working set, and every 246K / 480K-token restore was
        skipped (107-286 s cold each): checkpoints written at store time (ea34cfdc9) were deduplicated when RAM evicted
        them later."""
        if hasattr(payload, "cache_hash"):
            key = int(payload.cache_hash)
            lock, epochs, invalid = self._quarantine_state()
            with lock:
                if key in invalid:
                    with self._in_flight_lock:
                        if key in self._in_flight:
                            return False  # the old write still owns this destination
                    path = self._shard_path(shard_id)
                    if getattr(self, "_leases", {}).get(path, 0):
                        return False  # a reader still owns the old destination
                    self._purge_exact_file(key)
                    self._quarantine_marker(key).unlink(missing_ok=True)
                    invalid.discard(key)
                payload = _QuarantineSnapshot(
                    payload.cache_hash,
                    payload.token_ids,
                    payload.extra_hash,
                    payload.prompt_cache,
                    epochs.get(key, 0),
                )
        # DEFECT-4: keep the payload serveable from memory while it is written. Captured BEFORE the enqueue: a small
        # file can land before the enqueue returns, and a capture made after its ``_finish_write`` would never be popped.
        self._serve_capture(block_hashes, payload)
        ok = False
        try:
            ok = super()._enqueue_shard(shard_id, block_hashes, payload, **kw)
            if hasattr(payload, "cache_hash"):
                lock, epochs, invalid = self._quarantine_state()
                with lock:
                    stale = payload.write_epoch != epochs.get(payload.cache_hash, 0)
                if stale:
                    self.invalidate_exact(block_hashes)
                    ok = False
        finally:
            with self._in_flight_lock:
                writing = any(int(h) in self._in_flight for h in block_hashes)
            if not writing:
                self._unmark_finished(block_hashes)
                self._serve_pop(
                    block_hashes
                )  # dedup or inline: nothing of ours is in flight
        return ok

    def attach_budget(self, budget) -> None:
        """Put this namespace under the root-wide budget."""
        self.budget = budget
        from .apc.disk_budget import ensure_marker

        ns = self.dir.name
        ensure_marker(self.dir)  # the budget counts marked directories only
        budget.register_owner(ns, self._evict_path, self._in_flight_paths)
        self._budget_ns = ns

    def _in_flight_paths(self) -> set:
        with self._in_flight_lock:
            hashes = set(self._in_flight)
        with self._index_lock:
            paths = {self._index[h][0] for h in hashes if h in self._index}
            paths.update(self._exact_index[h] for h in hashes if h in self._exact_index)
        return paths

    def _evict_path(self, path) -> bool:
        """Drop one of this namespace's files on the budget's behalf (index and all)."""
        refs = self._chunks
        if refs is not None and apc_chunks.is_chunk(path):
            return self._evict_chunk(path, refs)
        if path in self._in_flight_paths():
            return False
        if getattr(self, "_leases", {}).get(path, 0) > 0:
            return False  # a resumable restore is reading it (apc_restore)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        removed = [h for h, stored in list(self._exact_index.items()) if stored == path]
        tok = self._tok_cache()
        lengths = {key: len(tok[key][0]) if key in tok else None for key in removed}
        self._drop_index_for_path(path)
        path.unlink(missing_ok=True)
        self._disk_bytes = max(0, self._disk_bytes - size)
        self.evictions += 1
        if refs is not None:
            self._delete_chunks(refs.drop(path))
        from .cache_observation import disk_event

        for key in removed:
            disk_event(self, "eviction", key, lengths[key], "disk_budget_or_superseded")
        return True

    def _drop_index_for_path(self, path) -> None:
        """Forget a file's index rows and the token tuples kept for its checkpoints.

        Every drop (budget eviction, quarantine, tiered demotion) comes through here,
        so the per-file token cache cannot outlive its file.
        """
        with self._index_lock:
            exact = [h for h, stored in self._exact_index.items() if stored == path]
        super()._drop_index_for_path(path)
        tok = self._tok_cache()
        metas = self.__dict__.setdefault("_exact_meta_by_hash", {})
        for h in exact:
            tok.pop(h, None)
            metas.pop(h, None)

    def _maybe_evict(self) -> int:
        budget = self.budget
        if budget is None:
            return int(super()._maybe_evict())
        before = self.evictions
        try:
            budget.enforce(keep={self._budget_ns})
        except Exception:
            logger.warning("APC disk: budget enforcement failed", exc_info=True)
        return int(self.evictions - before)

    # Called on the writer thread when a file finished and the queue is empty (the manager queues what was postponed).
    on_writer_idle: Any = None

    def _finish_write(self, block_hashes, ev) -> None:
        super()._finish_write(block_hashes, ev)
        # before the idle hook: the drain it triggers must see the lane free
        self._unmark_finished(block_hashes)
        self._serve_pop(block_hashes)  # DEFECT-4: the payload is no longer in flight
        hook = self.on_writer_idle
        if hook is not None and int(self.pending_bytes) == 0:
            try:
                hook()
            except Exception:
                logger.warning(
                    "APC disk: draining postponed writes failed", exc_info=True
                )

    # Called on the writer thread after a checkpoint file landed: ``(cache_hash, token_ids,
    # extra_hash)``. The manager uses it to drop the files that checkpoint supersedes.
    on_exact_written: Any = None

    def flush(self) -> None:
        if _ADMISSION.get():
            # Upstream's store_exact_cache joins the writer queue before admitting a checkpoint
            # (to release queued tensors). With write-behind that made the next store of a flush
            # wait for the previous file's disk write (~200 ms per 8K checkpoint on the 27B, in
            # the first decode step's prelude). The queue is bounded by
            # ``queue_max_bytes``; a full queue already makes the producer write by itself.
            return
        super().flush()

    def drain_on_close(self) -> None:
        """Cancel work still queued at the deadline; never abandon an active write."""
        self.on_writer_idle = None
        q = self._q
        deadline = time.monotonic() + stop_budget.limit(DISK_DRAIN_SECONDS)
        self._close_drain_deadline = deadline
        cancelled = []
        # Hold the queue mutex when removing items, so a worker cannot start one
        # while the deadline's remaining items are being cancelled.
        with q.all_tasks_done:
            while q.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                q.all_tasks_done.wait(remaining)
            while q.queue:
                cancelled.append(q._get())
            if cancelled:
                q.not_full.notify_all()
        for item in cancelled:
            shard_id, hashes, payload, ev, size = item
            self._record_cancelled_write(payload)
            with self._pending_lock:
                self._pending_bytes -= size
            self._finish_write(hashes, ev)
            q.task_done()
        # The worker may still be writing. Upstream close joins it before a new
        # store can clean partials or build an index.

    def _write_payload(self, shard_id, block_hashes, payload) -> bool:
        writer = threading.current_thread().name.startswith("apc-disk-")
        deadline = getattr(self, "_close_drain_deadline", None)
        if writer and deadline is not None and time.monotonic() >= deadline:
            # The worker may have removed this item just as the deadline fired.
            self._record_cancelled_write(payload)
            return False
        key = getattr(payload, "cache_hash", None)
        lock, epochs, invalid = self._quarantine_state()
        epoch = getattr(payload, "write_epoch", 0)
        with lock:
            if key in invalid or epoch != epochs.get(key, 0):
                return False
        t1 = time.perf_counter()
        ok = self._write_payload_impl(shard_id, block_hashes, payload)
        with lock:
            if key in invalid or epoch != epochs.get(key, 0):
                self._purge_exact_file(key)
                return False
            if writer:
                logger.info(
                    "APC write-behind: file written (ok=%s) in %.0f ms, %d tokens, wall %.3f",
                    ok,
                    (time.perf_counter() - t1) * 1e3,
                    len(getattr(payload, "token_ids", ())),
                    time.time() % 1000,
                )
            h = getattr(payload, "cache_hash", None)
            if ok and h is not None:
                tokens = tuple(map(int, payload.token_ids))
                self._tok_cache()[int(h)] = (_compact(tokens), int(payload.extra_hash))
                from .cache_observation import disk_event

                disk_event(self, "admission", int(h), len(tokens), "ssd_write")
        # Outside the lock: the hook reads the headers of every older prefix (seconds in a full tier), and a store on
        # the MLX thread takes the same lock. A quarantine that comes in between costs an older prefix, never a wrong hit.
        hook = self.on_exact_written
        if ok and h is not None and hook is not None:
            try:
                hook(int(h), tokens, int(payload.extra_hash))
            except Exception:
                logger.warning("APC disk: supersede hook failed", exc_info=True)
        return ok

    @staticmethod
    def _record_cancelled_write(payload) -> None:
        tokens = len(getattr(payload, "token_ids", ()))
        logger.warning("APC: cancelled queued SSD checkpoint (%d tokens)", tokens)
        _engagement.count("apc_disk_drain_cancelled")

    def _tok_cache(self) -> dict:
        cache: dict = self.__dict__.setdefault("_tok_by_hash", {})
        return cache

    def keep_recent(self, cache_hash) -> None:
        """Refresh the file times of a checkpoint and its chunks (the budget evicts the oldest first)."""
        path = self._shard_path_of(cache_hash)
        if path is None:
            return
        parsed = self._open_shard_header(path)
        info = apc_chunks.read_info(parsed[1]) if parsed is not None else None
        chunks = info["ids"] if info else []
        for f in [path, *(apc_chunks.chunk_path(self.dir, c) for c in chunks)]:
            with contextlib.suppress(OSError):
                os.utime(f, None)

    def exact_prefixes_of(self, tokens, extra_hash, exclude=None) -> list:
        """Hashes of the stored checkpoints whose tokens are a strict prefix of ``tokens``."""
        with self._index_lock:
            items = list(self._exact_index.items())
        prompt = _compact(tokens)
        out = []
        for h, path in items:
            if h == exclude:
                continue
            meta = self._exact_meta(h, path)
            if meta is None:
                continue
            stored, extra, _trimmable = meta
            if (
                extra == extra_hash
                and 0 < len(stored) < len(prompt)
                and np.array_equal(prompt[: len(stored)], stored)
            ):
                out.append(h)
        return out

    def drop_exact(self, cache_hash) -> bool:
        """Delete one checkpoint file (index and all); False when it is not stored here or busy."""
        with self._index_lock:
            path = self._exact_index.get(cache_hash)
        if path is None:
            return False
        ok = bool(self._evict_path(path))
        if ok:
            self._tok_cache().pop(cache_hash, None)
        return ok

    # --- Shared chunks (apc_chunks) ---

    def enable_chunks(self) -> None:
        """Store long checkpoints in shared chunks from now on. The references are rebuilt from the checkpoint files on
        disk; a checkpoint whose chunk is gone is dropped, and a chunk no checkpoint references is deleted."""
        refs = apc_chunks.ChunkRefs()
        with self._index_lock:
            paths = set(self._exact_index.values())
        broken = []
        for path in paths:
            info = apc_chunks.read_info(
                _upstream_apc._read_safetensors_metadata(path) or {}
            )
            if info is None:
                continue
            if all(apc_chunks.chunk_path(self.dir, c).exists() for c in info["ids"]):
                refs.set(path, info["ids"])
            else:
                broken.append(path)
        self._chunks = refs
        for path in broken:
            self.quarantine(path, "a shared chunk is missing")
        orphans = 0
        for p in self.dir.glob(f"{apc_chunks.PREFIX}*{apc_chunks.SUFFIX}"):
            if not refs.referenced(
                p.name[len(apc_chunks.PREFIX) : -len(apc_chunks.SUFFIX)]
            ):
                p.unlink(missing_ok=True)
                if self.budget is not None:
                    self.budget.forget(p)
                orphans += 1
        logger.info(
            "APC disk: shared chunks on (%d chunk(s) referenced by %d checkpoint(s); %d orphan(s) removed, %d broken checkpoint(s))",
            len(refs.counts),
            len(refs.by_file),
            orphans,
            len(broken),
        )

    def _delete_chunks(self, ids) -> None:
        """Delete chunks that lost their last reference, unless a write in progress has just claimed one (under the
        lock, so a write that found the file before this check keeps it)."""
        refs = self._chunks
        if refs is None or not ids:
            return
        gone = []
        with refs.lock:
            for cid in ids:
                if refs.counts.get(cid, 0) > 0 or refs.pending.get(cid, 0) > 0:
                    continue
                p = apc_chunks.chunk_path(self.dir, cid)
                p.unlink(missing_ok=True)
                lineage = self.__dict__.get("_lineage")
                if lineage is not None:
                    lineage.forget_chunk(cid)
                gone.append(p)
        # the lock order is budget, then refs (enforce holds the budget lock and takes refs.lock to evict a chunk): tell the
        # budget only after refs.lock is released, or two threads wait on each other for good
        if self.budget is not None:
            for p in gone:
                self.budget.forget(p)

    def _evict_chunk(self, path, refs) -> bool:
        """The budget picked a chunk (least recently used): the checkpoints that need it go with it."""
        cid = path.name[len(apc_chunks.PREFIX) : -len(apc_chunks.SUFFIX)]
        with refs.lock:
            if refs.pending.get(cid, 0) > 0:
                return False
            files = refs.files_of(cid)
            if any(f in refs.writing for f in files):
                return False
        busy = self._in_flight_paths()
        if any(f in busy for f in files):
            return False
        for f in files:
            if not self._evict_path(f):
                return False
            if self.budget is not None:
                self.budget.forget(f)
        self._delete_chunks([cid])
        return True

    def _write_exact_cache_snapshot(self, path, snapshot):
        refs = self._chunks
        if refs is not None and len(snapshot.token_ids) >= 2 * apc_chunks.CHUNK_TOKENS:
            written = self._write_chunked(path, snapshot, refs)
            if written is not None:
                return written
        written = super()._write_exact_cache_snapshot(path, snapshot)
        if written:
            with contextlib.suppress(OSError):
                self._count_written(path.stat().st_size)
        return written

    def _write_chunked(self, path, snapshot, refs):
        """Upstream's exact-cache snapshot (same metadata and arrays), written as shared chunks + this file; None when
        the checkpoint has no per-token arrays, a dtype or a strided buffer the chunk files cannot hold, or a prefix
        that trims (its reader seeks file offsets)."""
        import mlx.core as mx

        if not self._ensure_dir():
            raise OSError(f"APC disk cache directory unavailable: {self.dir}")
        t0 = time.perf_counter()
        n = len(snapshot.token_ids)
        if _upstream_apc._dense_checkpoint_trimmable(snapshot.prompt_cache, n):
            return None
        metadata: dict[str, str] = {
            "layout": "exact_cache_v1",
            "cache_hash": str(int(snapshot.cache_hash)),
            "extra_hash": str(int(snapshot.extra_hash)),
            "token_ids": ",".join(str(int(t)) for t in snapshot.token_ids),
            "num_entries": str(len(snapshot.prompt_cache)),
            "prefix_trimmable": "0",
            "store_id": self._exact_id_for(snapshot.cache_hash),
        }
        arrays: dict[str, Any] = {}
        for i, c in enumerate(snapshot.prompt_cache):
            if not self._snapshot_exact_cache_entry(c, f"c{i}", arrays, metadata):
                raise ValueError(f"unsupported exact-cache entry at index {i}")
        empty = _upstream_apc._extract_empty_tensor_specs(arrays)
        if empty:
            metadata[_upstream_apc._EMPTY_TENSORS_METADATA] = json.dumps(
                empty, separators=(",", ":"), sort_keys=True
            )
        S: int = apc_chunks.CHUNK_TOKENS
        # arrays that run at their own row rate are cut on their own rows (Qwen4's block summaries: 54.7 MiB of them a
        # store at 81,408 tokens, growing 64 bytes a token, until now written whole every time)
        rates = _declared_rates(snapshot.prompt_cache, arrays, n)
        axes = apc_chunks.seq_axes(arrays, n, rates)
        if not axes:
            return None
        # what mx.save_safetensors evaluates; the arrays are detached (detach_for_writer): no graph runs on this thread
        mx.eval(list(arrays.values()))
        # a cache with spare capacity serializes keys[..., :offset, :], a strided view: its ranges are copied one at a
        # time (rows_of), never the whole array at once
        views, dtypes = {}, {}
        for name, a in arrays.items():
            dtype = apc_chunks.st_dtype(a)
            if dtype is None:
                return None
            views[name], dtypes[name] = apc_chunks.byte_view(a), dtype

        def rows_of(name, ax, start, stop):
            view = views[name]
            if view is not None:
                return apc_chunks.rows(view, ax, start, stop)
            idx = [slice(None)] * arrays[name].ndim
            idx[ax] = slice(start, stop)
            # a new op on the CPU stream: nothing of the generating thread's GPU graph runs here
            part = mx.contiguous(arrays[name][tuple(idx)], stream=mx.cpu)
            mx.eval(part)
            out = apc_chunks.byte_view(part)
            if out is None:
                raise ValueError(f"{name}: no contiguous buffer")
            return out

        full = apc_chunks.full_chunks(n)
        ids: list[str] = []
        new_bytes = 0
        freed: list[str] = []
        written_new: list[str] = []
        refused = False
        with refs.lock:
            refs.writing.add(path)
        lineage = self.__dict__.setdefault("_lineage", apc_chunks.ChunkLineage())

        # one chunk covers CHUNK_TOKENS tokens, or CHUNK_TOKENS / rate rows for an array that runs at a rate; the
        # division is whole because _declared_rates keeps only a rate a chunk border ends on
        widths: dict[str, int] = {name: S // rates[name][0] for name in rates}

        def chunk_width(name) -> int:
            """Extent one chunk of ``name`` covers along its own sequence axis: tokens, or rows for a rate array."""
            return widths.get(name, S)

        def chunk_part(k):
            part = {}
            for name, ax in axes.items():
                w = chunk_width(name)
                shape = [int(d) for d in arrays[name].shape]
                shape[ax] = w
                part[name] = (
                    dtypes[name],
                    shape,
                    rows_of(name, ax, k * w, (k + 1) * w),
                )
            return part

        # chunk lineage: the K/V rows below a checkpoint's length never change, so a chunk whose token prefix (with the
        # extra hash and the chunked layout) an earlier store already covered keeps its id without hashing its bytes.
        # A rate array's chunk holds S / rate rows, so a store that has one must not reuse a key written by a store
        # that did not; the clause is added to the rate arrays only, which keeps today's ids for every checkpoint
        # without one (the old chunks stay shareable instead of being orphaned by this change).
        layout = sorted(
            (
                (
                    name,
                    dtypes[name],
                    [
                        -1 if i == axes[name] else int(d)
                        for i, d in enumerate(arrays[name].shape)
                    ],
                )
                + ((rates[name][0],) if name in rates else ())
            )
            for name in axes
        )
        keys = apc_chunks.ChunkLineage.keys(
            snapshot.token_ids, int(snapshot.extra_hash), layout, full
        )
        reused = 0
        reads = [1]  # chunks of an earlier process read back for proof by this store
        try:
            for k in range(full):
                cid = lineage.get(keys[k])
                if cid is None:
                    break
                if not apc_chunks.chunk_usable(
                    apc_chunks.chunk_path(self.dir, cid), cid, reads
                ):
                    lineage.forget_chunk(cid)
                    break
                with refs.lock:
                    refs.pending[cid] += 1
                    ok = apc_chunks.chunk_path(self.dir, cid).exists()
                    if not ok:
                        refs.pending[cid] -= 1
                        if refs.pending[cid] <= 0:
                            del refs.pending[cid]
                if not ok:
                    lineage.forget_chunk(cid)
                    break
                ids.append(cid)
                reused += 1
            if reused:
                # the safety check: hash the last reused chunk's real bytes; any difference and the whole lineage
                # is distrusted (this store takes the full path)
                last = apc_chunks.chunk_id(chunk_part(reused - 1))
                if last != ids[-1]:
                    logger.warning(
                        "APC disk: chunk lineage mismatch at chunk %d; hashing every chunk",
                        reused - 1,
                    )
                    for k in range(reused):
                        lineage.forget_key(keys[k])
                    with refs.lock:
                        for c in ids:
                            refs.pending[c] -= 1
                            if refs.pending[c] <= 0:
                                del refs.pending[c]
                    ids.clear()
                    reused = 0
            for k in range(full):
                if k < reused:
                    cid = ids[k]
                    cpath = apc_chunks.chunk_path(self.dir, cid)
                    with contextlib.suppress(OSError):
                        os.utime(cpath, None)
                    if self.budget is not None:
                        self.budget.note_written(cpath, None)
                    continue
                part = chunk_part(k)
                cid = apc_chunks.chunk_id(part)
                with refs.lock:
                    refs.pending[cid] += 1
                ids.append(cid)
                cpath = apc_chunks.chunk_path(self.dir, cid)
                size = None
                if apc_chunks.chunk_usable(cpath, cid, reads):
                    with contextlib.suppress(OSError):
                        os.utime(cpath, None)
                else:
                    if self.budget is not None and not self.budget.allow_write(
                        sum(int(d.nbytes) for _, _, d in part.values())
                    ):
                        raise _ChunkSpaceRefusedError(cid)
                    size = apc_chunks.write_safetensors(cpath, part)
                    new_bytes += size
                    written_new.append(cid)
                if self.budget is not None:
                    self.budget.note_written(cpath, size)
                lineage.put(keys[k], cid)
            main = {}
            for name, a in arrays.items():
                shape = [int(d) for d in a.shape]
                if name in axes:
                    ax = axes[name]
                    # a rate array's own length is its rows, not the tokens
                    total = rates[name][1] if name in rates else n
                    w = chunk_width(name)
                    data = rows_of(name, ax, full * w, total)
                    shape[ax] = total - full * w
                elif views[name] is not None:
                    data = views[name]
                else:
                    data = rows_of(name, 0, 0, int(a.shape[0])) if a.ndim else None
                    if data is None:
                        raise ValueError(f"{name}: strided scalar")
                main[name] = (dtypes[name], shape, data)
            chunked: dict[str, Any] = {"S": S, "n": n, "axes": axes, "ids": ids}
            if rates:
                # {name: [tokens per row, rows]}: a reader that does not know this field pieces the same arrays out at n
                # rows and the lengths do not add up, so it refuses the file instead of restoring a wrong checkpoint
                chunked["rates"] = {
                    name: [r, rows] for name, (r, rows) in rates.items()
                }
            metadata[apc_chunks.META_KEY] = json.dumps(chunked, separators=(",", ":"))
            if self.budget is not None and not self.budget.allow_write(
                sum(int(d.nbytes) for _, _, d in main.values() if d is not None)
            ):
                raise _ChunkSpaceRefusedError(str(path))
            size = apc_chunks.write_safetensors(path, main, metadata)
            new_bytes += size
            freed = refs.set(path, ids)
        except _ChunkSpaceRefusedError:
            refused = True
        finally:
            # A later chunk/manifest can fail after earlier pieces reached the
            # SSD. Those bytes were still written even when no checkpoint lands.
            self._count_written(new_bytes)
            with refs.lock:
                refs.writing.discard(path)
                for cid in ids:
                    refs.pending[cid] -= 1
                    if refs.pending[cid] <= 0:
                        del refs.pending[cid]
        if refused:
            # the chunks this call wrote belong to no checkpoint: remove them (one shared by another file stays)
            self._delete_chunks(written_new)
            raise _ChunkSpaceRefusedError(str(path))
        self._delete_chunks(freed)
        self._disk_bytes += size
        with self._index_lock:
            self._exact_index[int(snapshot.cache_hash)] = path
        self._maybe_evict()
        logger.info(
            "APC disk: %d-token checkpoint as %d shared chunk(s) + a %d-token tail, %.0f MiB written in %.0f ms",
            n,
            len(ids),
            n - full * S,
            new_bytes / (1 << 20),
            (time.perf_counter() - t0) * 1000,
        )
        return [int(snapshot.cache_hash)]

    def _open_shard_header(self, shard_path):
        scope = _LOGICAL_HEADER.get()
        if scope is not None and scope[0] == str(shard_path):
            return scope[1]
        return super()._open_shard_header(shard_path)

    # ── resumable restore (apc_restore.RestoreTicket) ───────────────────────────────────────────────────────
    def _lease(self, path) -> None:
        """A file being read is not deleted under the reader: ``_evict_path`` (cleanup and superseding
        writes) refuses a leased one. MLX thread only; ``TieredDiskStore`` also defers deletes."""
        leases = self.__dict__.setdefault("_leases", {})
        leases[path] = leases.get(path, 0) + 1

    def _release(self, path) -> None:
        leases = self.__dict__.get("_leases", {})
        left = leases.get(path, 0) - 1
        if left > 0:
            leases[path] = left
        else:
            leases.pop(path, None)

    def _staged_tickets(self) -> dict:
        staged: dict = self.__dict__.setdefault("_staged", {})
        return staged

    def _stage(self, ticket) -> None:
        """A finished ticket waits here for the lookup that takes its arrays over."""
        self._staged_tickets()[ticket.path] = ticket

    def _unstage(self, ticket) -> None:
        staged = self._staged_tickets()
        key = ticket.path
        if staged.get(key) is ticket:
            del staged[key]
        live = self.__dict__.get("_live_tickets")
        if live is not None:
            live.discard(ticket)

    def _take_staged(self, path, info, min_capacity):
        """The finished ticket for ``path`` when it was built for exactly this checkpoint and capacity; taken out of the table
        (a second lookup finds the RAM entry the first one stored, or restores on its own)."""
        staged = self.__dict__.get("_staged")
        ticket = staged.get(path) if staged else None
        if ticket is None or not ticket.done:
            return None
        if (
            ticket.info["ids"] != info["ids"]
            or int(ticket.info["n"]) != int(info["n"])
            or ticket.min_capacity != min_capacity
        ):
            return None
        del staged[path]
        _PREPAID.set(0)  # the arrays are in the allocator's count from here
        return ticket

    def _unpin_chunks(self, ids) -> None:
        refs = self._chunks
        if refs is not None and ids:
            self._delete_chunks(refs.unpin(list(ids)))

    def live_tickets(self) -> list:
        return list(self.__dict__.get("_live_tickets", ()))

    def restore_begin(self, path, tokens, extra_hash, min_capacity=None):
        """A ticket that builds the padded arrays of the chunked checkpoint at ``path`` in steps, or None when the restore
        is better done by the plain lookup: no chunk references, an unreadable header, a chunk already gone, or a file
        that is not a chunked checkpoint. The ticket holds the pins and the lease from here until it ends."""
        import mlx.core as mx

        refs = self._chunks
        if refs is None:
            return None
        for live in self.live_tickets():
            if live.path == path and live.state == "running":
                live.holders += 1
                return live
        parsed = self._open_shard_header(path)
        if parsed is None:
            return None
        entries, metadata, _start = parsed
        if metadata.get("layout") != "exact_cache_v1":
            return None
        info = apc_chunks.read_info(metadata)
        if info is None or not info["ids"]:
            return None
        self._lease(path)
        pinned = list(info["ids"])
        if not refs.pin(
            pinned, lambda cid: apc_chunks.chunk_path(self.dir, cid).exists()
        ):
            self._release(path)
            return None
        try:
            arrays = cast("dict[str, Any]", mx.load(str(path), format="safetensors"))
            steps = self._chunked_arrays_steps(
                path, entries, arrays, info, metadata, min_capacity
            )
        except Exception:
            self._unpin_chunks(pinned)
            self._release(path)
            logger.warning(
                "APC restore ticket: could not open %s", path.name, exc_info=True
            )
            return None
        from .apc_restore import RestoreTicket

        ticket = RestoreTicket(
            self,
            path,
            info,
            steps,
            arrays,
            pinned,
            tokens=tuple(map(int, tokens)),
            extra_hash=int(extra_hash),
            min_capacity=min_capacity,
        )
        self.__dict__.setdefault("_live_tickets", set()).add(ticket)
        return ticket

    def staged_headroom_adjust(self) -> int:
        """Bytes the in-progress tickets will still allocate (not yet in the allocator's count), to keep out of the headroom
        other requests see."""
        return sum(t.unallocated() for t in self.__dict__.get("_live_tickets", ()))

    def _chunked_arrays(
        self, path, entries, arrays, info, metadata=None, min_capacity=None
    ):
        """The per-token arrays of a chunked checkpoint (chunks + tail) at the capacity the restore will need, and the header
        entries that describe them at their logical length; None when a chunk is missing or does not match.

        Each array is allocated once at its padded capacity (``min_capacity`` rounded up to the entry's step, never below the
        logical length) and evaluated first; then each chunk is read (one eval) and copied into its slice of every array (one
        eval), so a command buffer holds one chunk (far under the Metal watchdog that one 800K-token concatenate tripped,
        SPEC-58) and the upstream capacity pad finds the capacity met and copies nothing.

        A restore that ran in steps beside other rows (``restore_begin``) has built these arrays already: they are taken
        over here, the same bytes the loop below would have produced."""
        staged = self._take_staged(path, info, min_capacity)
        if staged is not None:
            for name in info["axes"]:
                arrays[name] = staged.arrays[name]
            logical = staged.logical
            staged.close()
            return logical
        # the whole plain loop runs on this (the MLX) thread -- the counter is the engagement
        # proof the stepped path did NOT run (SPEC-65c Q1)
        _engagement.count("apc_restore_plain_chunked")
        steps = self._chunked_arrays_steps(
            path, entries, arrays, info, metadata, min_capacity
        )
        try:
            while True:
                next(steps)
        except StopIteration as stop:
            return stop.value
        except _ChunkMissingError as exc:
            self.quarantine(path, f"shared chunk {exc.cid[:12]} missing")
            return None

    def _chunked_arrays_steps(
        self, path, entries, arrays, info, metadata=None, min_capacity=None
    ):
        """``_chunked_arrays`` as a generator: yields ``(kind, bytes)`` after every MLX eval it makes (kind ``plan`` with the
        padded bytes once, ``zero`` per allocated array, ``load`` and ``copy`` per chunk); its return value is the result of
        ``_chunked_arrays``. A missing chunk raises ``_ChunkMissingError``."""
        import mlx.core as mx

        parts = []
        t_load = time.perf_counter()
        t_cat = 0.0
        t_max = 0.0
        for cid in info["ids"]:
            cpath = apc_chunks.chunk_path(self.dir, cid)
            if not cpath.exists():
                raise _ChunkMissingError(cid)
            parts.append(mx.load(str(cpath), format="safetensors"))
            with contextlib.suppress(OSError):
                os.utime(cpath, None)
            if self.budget is not None:
                self.budget.note_written(cpath)
        logical = dict(entries)
        virtual = max((int(e["data_offsets"][1]) for e in entries.values()), default=0)
        n = int(info["n"])
        rates = info.get("rates") or {}
        plans = []
        for name, ax in info["axes"].items():
            entry, tail = entries.get(name), arrays.get(name)
            if entry is None or tail is None or any(name not in p for p in parts):
                return None
            # an array that runs at a rate has n // rate rows, and it is never padded past them: the kernel reuses the
            # cached blocks only while their count is <= the complete blocks of the prompt, so a capacity pad would
            # silently turn every block off after a restore
            total = int(rates[name][1]) if name in rates else n
            capacity = total
            if name not in rates and min_capacity is not None and int(min_capacity) > n:
                step = int((metadata or {}).get(name.rsplit("_", 1)[0] + "_step", 256))
                capacity = int(min_capacity)
                if step > 0:
                    capacity = -(-capacity // step) * step
            pieces = [p[name] for p in parts] + [tail]
            if sum(int(x.shape[ax]) for x in pieces) != total:
                return None
            shape = list(pieces[0].shape)
            shape[ax] = capacity
            plans.append((name, ax, entry, pieces, shape, capacity))
        fulls = {
            name: mx.zeros(tuple(shape), dtype=pieces[0].dtype)
            for name, _ax, _e, pieces, shape, _c in plans
        }
        yield "plan", sum(int(f.nbytes) for f in fulls.values())

        # The padded arrays are evaluated (allocated and zeroed, one array per eval) BEFORE any chunk is copied in: a
        # slice-update of a still-lazy array cannot run in place, so every update copied its whole 0.8 GB array (production
        # 12-19: 7.8-12 s for 21 GB, 2.7 GB/s; the phases alone sum to 1.3 s: raw read 0.9, zero fill 0.4, load 0.6, copy 0.2).
        # Then per chunk: one eval materialises that chunk's arrays (file read), one eval copies all of them into the padded
        # arrays (the chunk is released afterwards, so only one is resident at a time).
        def timed(items) -> None:
            nonlocal t_cat, t_max
            t0 = time.perf_counter()
            mx.eval(items)
            dt = time.perf_counter() - t0
            t_cat += dt
            t_max = max(t_max, dt)

        for full in fulls.values():
            timed(full)
            yield "zero", int(full.nbytes)
        offsets = {name: 0 for name in fulls}
        for k in range(len(parts) + 1):
            piece_bytes = sum(
                int(pieces[k].nbytes) for _n, _a, _e, pieces, _s, _c in plans
            )
            timed([pieces[k] for _n, _a, _e, pieces, _s, _c in plans])
            yield "load", 0
            for name, ax, _e, pieces, shape, _c in plans:
                piece = pieces[k]
                width = int(piece.shape[ax])
                at = offsets[name]
                index = [slice(None)] * len(shape)
                index[ax] = slice(at, at + width)
                fulls[name][tuple(index)] = piece
                offsets[name] = at + width
                pieces[k] = None
            timed(list(fulls.values()))
            if k < len(parts):
                parts[k] = {}
            yield "copy", piece_bytes
        for name, ax, entry, _p, _s, capacity in plans:
            full = fulls[name]
            total = int(rates[name][1]) if name in rates else n
            nbytes = int(full.nbytes) * total // capacity
            logical_shape = [int(d) for d in entry["shape"]]
            logical_shape[ax] = total
            # offsets past the file's own data: the bounds check sees a consistent span, and no reader seeks there
            logical[name] = dict(
                entry, shape=logical_shape, data_offsets=[virtual, virtual + nbytes]
            )
            virtual += nbytes
            arrays[name] = full
        logger.info(
            "APC disk restore (chunked): %d chunk file(s) opened in %.0f ms, padded build %.0f ms (longest eval %.0f ms)",
            len(parts),
            (time.perf_counter() - t_load - t_cat) * 1000,
            t_cat * 1000,
            t_max * 1000,
        )
        return logical

    def _write_payload_impl(self, shard_id, block_hashes, payload) -> bool:
        budget = self.budget
        if budget is None:
            ok = bool(super()._write_payload(shard_id, block_hashes, payload))
            if ok:
                _fsync_file_and_dir(self._shard_path(shard_id))
            return ok
        from mlx_vlm.apc import _cache_nbytes

        path = self._shard_path(shard_id)
        try:
            exact = hasattr(payload, "prompt_cache")
            size = _cache_nbytes(
                payload.prompt_cache
                if exact
                else payload.layer_keys + payload.layer_values
            )
        except Exception:
            size = 0
        if (
            exact
            and self._chunks is not None
            and len(getattr(payload, "token_ids", ())) >= 2 * apc_chunks.CHUNK_TOKENS
        ):
            # shared chunks: the chunks an earlier turn wrote are not written again, so the logical size (20 GB for an
            # 800K-token Qwen4 checkpoint) is not what lands on the disk; _write_chunked asks the budget for each new
            # file instead. Production 12-12 06:39-06:50: 36-43 GiB free against a 27.9 GiB reserve refused every
            # 360-800K-token checkpoint whose new bytes were a few GiB, and the next turns found nothing on the SSD.
            size = 0
        if not budget.allow_write(size):
            self._notify_write_callback(self._write_failure_callback, len(block_hashes))
            return False
        try:
            # mirrors upstream's _write_payload, but keeps the error: a failed write drops
            # this checkpoint, leaves no temp file, and pauses spilling (one warning)
            with self._write_lock:
                if hasattr(payload, "prompt_cache"):
                    self._write_exact_cache_snapshot(path, payload)
                else:
                    self._write_layer_major_snapshot(path, payload)
                _fsync_file_and_dir(path)
        except Exception as e:
            from yunshu_engine.apc.disk_budget import sweep_tmp

            sweep_tmp(path.parent, path.stem)
            if isinstance(e, _ChunkSpaceRefusedError):
                # the reserve gate, as allow_write above: the budget already warned and paused spilling
                self._notify_write_callback(
                    self._write_failure_callback, len(block_hashes)
                )
                return False
            if isinstance(e, OSError):
                budget.record_failure(e)
            else:  # this one checkpoint cannot be serialized; the disk is fine
                logger.warning("APC disk: checkpoint not saved (%s)", e)
            self._notify_write_callback(self._write_failure_callback, len(block_hashes))
            return False
        budget.note_written(path)
        self._maybe_evict()  # now that the new file is counted
        self._notify_write_callback(self._write_success_callback, len(block_hashes))
        return True

    def discard_damaged(self, path, seen) -> None:
        """The read-ahead thread found ``path`` (the file of stat ``seen``) damaged: delete it unless a store has
        rewritten it meanwhile. The restore that wanted it is then a miss, and the next store writes it again."""
        refs = self._chunks
        with refs.lock if refs is not None else contextlib.nullcontext():
            if not apc_chunks.remove_if_same(path, seen):
                return
        if not apc_chunks.is_chunk(path):
            self.quarantine(path, "does not match its hash")
            return
        logger.warning("APC disk: %s does not match its hash, removed", path.name)
        lineage = self.__dict__.get("_lineage")
        if lineage is not None:
            lineage.forget_chunk(
                path.name[len(apc_chunks.PREFIX) : -len(apc_chunks.SUFFIX)]
            )
        if self.budget is not None:
            self.budget.forget(path)

    def quarantine(self, path, why: str) -> None:
        """Invalidate one persisted file: delete it and forget it, so it is never read
        again and the lookup that hit it prefills cold."""
        logger.warning(
            "APC disk: %s unusable (%s), dropped", getattr(path, "name", path), why
        )
        self.invalidated = getattr(self, "invalidated", 0) + 1
        try:
            self._drop_index_for_path(path)
        finally:
            try:
                size = path.stat().st_size
                path.unlink()
                self._disk_bytes = max(0, self._disk_bytes - size)
            except OSError:
                pass
            refs = self._chunks
            if refs is not None:
                self._delete_chunks(refs.drop(path))
                if self.budget is not None:
                    self.budget.forget(path)

    def _file_complete(self, path) -> bool:
        """The file's tensor payload is all there (a torn write or truncation is not)."""
        parsed = self._open_shard_header(path)
        if parsed is None:
            return False
        entries, _meta, data_start = parsed
        try:
            end = max(
                (
                    int(e["data_offsets"][1])
                    for e in entries.values()
                    if "data_offsets" in e
                ),
                default=0,
            )
            return bool(path.stat().st_size >= data_start + end)
        except (OSError, KeyError, TypeError, ValueError, IndexError):
            return False

    _DTYPE_BYTES = {
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
        "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
        "U32": 4, "I32": 4, "F32": 4,
        "U64": 8, "I64": 8, "F64": 8,
    }  # fmt: skip

    def _header_matches_payload(self, path) -> bool:
        """Every tensor's declared shape x dtype size equals its byte span, inside the file.

        MLX reports a bit-flipped huge dimension as an allocation failure, which looks
        transient; a header that does not describe its own payload is corruption."""
        parsed = self._open_shard_header(path)
        if parsed is None:
            return False
        entries, _meta, data_start = parsed
        try:
            size = path.stat().st_size
            for entry in entries.values():
                itemsize = self._DTYPE_BYTES.get(entry["dtype"])
                begin, end = (int(x) for x in entry["data_offsets"])
                count = 1
                for dim in entry["shape"]:
                    if int(dim) < 0:
                        return False
                    count *= int(dim)
                if itemsize is None or end - begin != count * itemsize:
                    return False
                if begin < 0 or data_start + end > size:
                    return False
        except (OSError, KeyError, TypeError, ValueError):
            return False
        return True

    def find_exact_prefix(
        self,
        token_ids,
        *,
        extra_hash=0,
        max_prefix_tokens=None,
        min_prefix_tokens=0,
        block_size=16,
    ):
        """The longest stored checkpoint the prompt extends (same contract as upstream DiskBlockStore.find_exact_prefix).
        Upstream re-opens and re-parses every stored shard header per call (its header cache holds 4), so a lookup cost grew
        with every checkpoint ever written (warm TTFT 120 -> 560 ms over 16 repeats); here each checkpoint's parsed header is
        kept once, as int32 tokens, until its file is dropped, and a call only compares tokens."""
        if _RAM_ONLY.get():
            return None
        try:
            prompt = _compact(token_ids)
            max_len = len(prompt) - 1
            if max_prefix_tokens is not None and max_prefix_tokens > 0:
                max_len = min(max_len, int(max_prefix_tokens))
            if max_len <= min_prefix_tokens:
                return None  # nothing longer than what the caller already holds can match: no scan
            for _ in range(
                4
            ):  # a best file gone from disk is dropped and the next best taken
                best = self._best_exact_prefix(
                    prompt, extra_hash, max_len, min_prefix_tokens, block_size
                )
                if best is None or self._shard_path_of(best[0]) is not None:
                    return best
            return None
        except Exception:
            logger.warning("APC disk: index lookup failed, going cold", exc_info=True)
            return None

    def _shard_path_of(self, cache_hash):
        """The file of an indexed checkpoint, or None (and the index row dropped) when it is missing."""
        with self._index_lock:
            path = self._exact_index.get(cache_hash)
        if path is None:
            return None
        if not path.exists():
            self._drop_index_for_path(path)
            return None
        return path

    def _exact_meta(self, cache_hash, path):
        """(int32 tokens, extra_hash, trimmable) of one checkpoint file, parsed once; None when it is not an exact checkpoint."""
        metas = self.__dict__.setdefault("_exact_meta_by_hash", {})
        got = metas.get(cache_hash)
        if got is not None and got[0] == path:
            return got[1]
        with self.__dict__.setdefault("_meta_parse_lock", threading.Lock()):
            got = metas.get(
                cache_hash
            )  # the warm-up thread may have parsed it while this call waited
            if got is not None and got[0] == path:
                return got[1]
            return self._parse_exact_meta(metas, cache_hash, path)

    def _parse_exact_meta(self, metas, cache_hash, path):
        parsed = self._open_shard_header(path)
        meta = None
        if parsed is not None and parsed[1].get("layout") == "exact_cache_v1":
            try:
                kept = self._tok_cache().get(cache_hash)
                tokens = (
                    kept[0]
                    if kept is not None
                    else _tokens_from_header(parsed[1].get("token_ids", ""))
                )
                meta = (
                    tokens,
                    int(parsed[1].get("extra_hash", "0")),
                    parsed[1].get("prefix_trimmable") == "1",
                )
            except (TypeError, ValueError):
                meta = None
        metas[cache_hash] = (path, meta)
        return meta

    def warm_exact_meta(self) -> threading.Thread:
        """Parse every indexed exact checkpoint's header and token list on a background thread, so the first long lookup after a restart
        compares tokens instead of reading and parsing every stored file on the MLX thread (12-21 02:44: the first 257K-token request
        after a deploy stalled the MLX thread 2.4 s in this scan). Safe beside lookups: a row is parsed once, by whoever gets there first."""

        def run() -> None:
            with self._index_lock:
                entries = list(self._exact_index.items())
            for cache_hash, path in entries:
                try:
                    self._exact_meta(cache_hash, path)
                except Exception:  # noqa: BLE001 - a bad file is the lookup's problem, not the warm-up's
                    logger.debug("APC meta warm-up skipped %s", path, exc_info=True)

        t = threading.Thread(target=run, name="apc-meta-warm", daemon=True)
        t.start()
        return t

    def exact_meta_bytes(self) -> int:
        """Bytes of token arrays this store keeps for its checkpoints (4 per token, shared by both caches)."""
        seen = {}
        for _path, meta in self.__dict__.get("_exact_meta_by_hash", {}).values():
            if meta is not None:
                seen[id(meta[0])] = meta[0].nbytes
        for tokens, _extra in self._tok_cache().values():
            seen[id(tokens)] = tokens.nbytes
        return sum(seen.values())

    def _best_exact_prefix(self, prompt, extra_hash, max_len, min_len, block_size):
        with self._index_lock:
            entries = list(self._exact_index.items())
        metas = self.__dict__.setdefault("_exact_meta_by_hash", {})
        if len(metas) > len(entries):  # rows of a cleared index: forget them
            live = {h for h, _ in entries}
            for h in [h for h in metas if h not in live]:
                del metas[h]
        best = None
        for cache_hash, path in entries:
            meta = self._exact_meta(cache_hash, path)
            if meta is None or meta[1] != extra_hash:
                continue
            stored, _extra, trimmable = meta
            if not trimmable:
                k = min(16, len(stored))
                if (
                    len(stored) > max_len
                    or len(stored) <= min_len
                    or not np.array_equal(prompt[:k], stored[:k])
                ):
                    continue  # cannot match (a non-trimmable checkpoint matches whole or not at all)
            n = _match_len(prompt, stored, max_len, block_size, trimmable)
            if n > min_len and (best is None or n > best[1]):
                best = (int(cache_hash), n)
        return best

    def _load_exact_cache_file(self, path, **kwargs):
        """Use MLX's native reader, retaining upstream header/cache validation."""
        import mlx.core as mx

        parsed = self._open_shard_header(path)
        if parsed is None:
            return None
        entries, metadata, data_start = parsed
        if metadata.get("layout") != "exact_cache_v1":
            return None
        # format: a decompressed tier file (apc_storage) has no .safetensors suffix
        t_start = time.perf_counter()
        arrays = cast("dict[str, Any]", mx.load(str(path), format="safetensors"))
        info = apc_chunks.read_info(metadata)
        if info is not None:
            logical = self._chunked_arrays(
                path,
                entries,
                arrays,
                info,
                metadata,
                kwargs.get("min_capacity_tokens"),
            )
            if logical is None:
                return None
            entries = logical
        mapped = {}
        for name, entry in entries.items():
            array = arrays.get(name)
            bounds = _upstream_apc._safetensors_tensor_bounds(entry)
            if array is None or bounds is None:
                return None
            axis = (info or {}).get("axes", {}).get(name)
            want = list(entry["shape"])
            if axis is not None and len(array.shape) == len(want):
                want[axis] = array.shape[
                    axis
                ]  # a chunked array is built at its padded capacity
            if tuple(array.shape) != tuple(want):
                return None
            key = (tuple(entry["data_offsets"]), tuple(entry["shape"]), entry["dtype"])
            mapped[key] = array
        token = _EXACT_DISK_ARRAYS.set((str(path), data_start, mapped))
        header = (
            _LOGICAL_HEADER.set((str(path), (entries, metadata, data_start)))
            if info is not None
            else None
        )
        t_build = time.perf_counter()
        try:
            return super()._load_exact_cache_file(path, **kwargs)
        finally:
            logger.info(
                "APC disk restore: %s open+chunks %.0f ms, cache build+eval %.0f ms",
                path.name,
                (t_build - t_start) * 1000,
                (time.perf_counter() - t_build) * 1000,
            )
            if header is not None:
                _LOGICAL_HEADER.reset(header)
            _EXACT_DISK_ARRAYS.reset(token)

    def _read_failure_report(self, path) -> str:
        """Which file was short when a lazy read fails (MLX names none): see apc_chunks.read_failure_report."""
        try:
            return apc_chunks.read_failure_report(self.dir, Path(path))
        except Exception as exc:  # a diagnostic never replaces the failure it describes
            return f"(no read report: {type(exc).__name__}: {exc})"

    def observe_prefill(self, tokens: int, seconds: float) -> None:
        """A real prefill: ``tokens`` computed in ``seconds`` (EMA; drives the cost of reading against computing).
        The seconds hold a request's fixed costs too (admission, the first step), which can only make a prompt look slow:
        a short one may raise the rate and never lowers it. The follow-up turns of a chat, 300 new tokens each, would
        otherwise settle it at a tenth of the real one."""
        if tokens < 256 or not math.isfinite(seconds) or seconds <= 0:
            return
        tps = tokens / seconds
        if tokens < PREFILL_SAMPLE_TOKENS and tps < (
            self.prefill_tps or DEFAULT_PREFILL_TPS
        ):
            return
        if not self.prefill_observed:
            self.prefill_tps, self.prefill_observed = tps, True
        else:
            self.prefill_tps = 0.8 * self.prefill_tps + 0.2 * tps

    def _note_read(self, cache_hash, seconds: float) -> None:
        nbytes = self.exact_cache_bytes(cache_hash)
        if nbytes >= (64 << 20):  # smaller reads time the launch, not the device
            bps = nbytes / max(seconds, 1e-6)
            self.eff_bps = bps if not self.eff_bps else 0.7 * self.eff_bps + 0.3 * bps

    def worth_reading(self, cache_hash, gained_tokens: int) -> bool:
        """Whether reading this checkpoint is quicker than computing the ``gained_tokens`` it adds (unmeasured: yes)."""
        if not self.eff_bps or not self.prefill_tps:
            return True
        reading = self.exact_cache_bytes(cache_hash) / self.eff_bps
        return bool(reading < gained_tokens / self.prefill_tps)

    def load_exact_cache(self, cache_hash, **kwargs):
        if _RAM_ONLY.get():
            return None
        with self._index_lock:
            path = self._exact_index.get(cache_hash)
        t0 = time.perf_counter()
        try:
            with _phase("load"):
                loaded = super().load_exact_cache(cache_hash, **kwargs)
            if loaded is not None:
                self._note_read(cache_hash, time.perf_counter() - t0)
        except Exception as e:
            if _is_transient_load_error(e) and (
                path is None or self._header_matches_payload(path)
            ):
                logger.warning("APC disk: load failed (%s), going cold", e)
            elif path is not None:
                # the drop must say why: the bare exception class hid the cause of every RuntimeError drop
                logger.warning(
                    "APC disk: load of %s raised %s: %s\n%s",
                    getattr(path, "name", path),
                    type(e).__name__,
                    e,
                    self._read_failure_report(path),
                    exc_info=True,
                )
                self.quarantine(path, f"load raised {type(e).__name__}: {e}")
            return None
        if loaded is None:
            if path is not None and path.exists() and not self._file_complete(path):
                self.quarantine(path, "torn or truncated")
            return None
        if self.validator is not None:
            try:
                ok = bool(self.validator(loaded[0], loaded[2]))
            except Exception:
                ok = False
            if not ok:
                if path is not None:
                    self.quarantine(
                        path,
                        "structure does not match the model: "
                        + str(
                            getattr(self.validator, "last_reason", None)
                            or getattr(check_loaded_cache, "last_reason", None)
                        ),
                    )
                return None
        self.last_loaded_key = int(cache_hash)
        scope = _DISK_RESTORE.get()
        if scope is not None:
            scope[0] = int(_upstream_apc._cache_nbytes(loaded[2]))
        return loaded

    def load_layer_major_prefix(self, *args, **kwargs):
        try:
            return super().load_layer_major_prefix(*args, **kwargs)
        except Exception:
            logger.warning("APC disk: block restore failed, going cold", exc_info=True)
            return None

    # ``(token_ids, extra_hash, prompt_cache) -> bool``: the manager's gain rule
    # for a checkpoint too large for RAM; the cache is used only for telemetry.
    write_due: Any = None

    def save_exact_cache(
        self, cache_hash, token_ids, extra_hash, prompt_cache, *, synchronous=False
    ) -> bool:
        self.last_write_deferred_gap = None
        if not synchronous:
            return True  # kept in RAM for now; written on eviction
        # synchronous: too large to retain in RAM, and nothing else holds these arrays, so no later write happens. An
        # older disk copy serves the next turn when computing the difference is quicker than the write and no real wait
        if self.write_due is not None and not self.write_due(
            token_ids, extra_hash, prompt_cache
        ):
            return False
        # Upstream serializes it on the calling (MLX)
        # thread because generation would mutate a live cache after the call. An owned snapshot (a reference checkpoint:
        # the finished row's own buffers) is never mutated again, so it goes to the writer the way an eviction handoff
        # does (the bound raised for this entry, its bytes counted as outstanding until written). Production 12-11: a
        # 680-700K-token Qwen4 checkpoint over the 16 GiB RAM tier held the MLX thread 3.8-4.9 s at every turn end.
        if _OWNED_SNAPSHOT.get():
            from mlx_vlm.apc import _cache_nbytes

            size = int(_cache_nbytes(prompt_cache))
            self._mark_handoff(cache_hash, size, len(token_ids))
            with self.alone_in_queue(int(self.pending_bytes) + size):
                queued = self.write_now(
                    cache_hash, token_ids, extra_hash, prompt_cache, False
                )
            with self._in_flight_lock:
                in_flight = int(cache_hash) in self._in_flight
            if not queued or not in_flight:
                # nothing is being written for it: refused, written already, or deduplicated because the same file is
                # on disk (upstream returns before any _finish_write, so a mark set here would never clear: production
                # 12-11 23:22, re-stored head checkpoints leaked their bytes into the outstanding total until the APC
                # headroom read 18 GiB with 81 GiB free and restores were skipped)
                self._unmark_finished([cache_hash])
            logger.info(
                "APC: %d-token checkpoint over the RAM budget handed to the SSD writer (%.0f MiB)",
                len(token_ids),
                size / (1 << 20),
            )
            return queued
        return self.write_now(cache_hash, token_ids, extra_hash, prompt_cache, True)

    def write_now(
        self, cache_hash, token_ids, extra_hash, prompt_cache, synchronous=False
    ) -> bool:
        if not synchronous:
            # the queued payload is serialized on the writer thread, which cannot evaluate a graph
            # owned by this thread's stream
            prompt_cache = detach_for_writer(prompt_cache)
        return bool(
            super().save_exact_cache(
                cache_hash, token_ids, extra_hash, prompt_cache, synchronous=synchronous
            )
        )


def _arrays_of(obj) -> list:
    """The MLX arrays an object holds in its attributes, one level into lists, tuples and dicts."""
    import mlx.core as mx

    found: list = []
    if type(obj) in (list, tuple):
        for c in obj:
            found += [c] if isinstance(c, mx.array) else _arrays_of(c)
        return found
    for v in getattr(obj, "__dict__", {}).values():
        if isinstance(v, dict):
            items = list(v.values())
        elif isinstance(v, (list, tuple)):
            items = list(v)
        else:
            items = [v]
        for x in items:
            if isinstance(x, mx.array):
                found.append(x)
            elif isinstance(x, (list, tuple)):
                found += [y for y in x if isinstance(y, mx.array)]
            elif x is not obj and _is_cache(x):
                found += _arrays_of(x)
    return found


def _own_array(a, offset=None):
    """A separate array object over the same buffer (no copy). An in-place write to the source (``keys[..., a:b, :] = x``)
    rebinds the source object only, so the holder of this one keeps what it had. ``offset``: also cut spare capacity."""
    if offset is not None and a.ndim >= 3 and 0 < offset < a.shape[-2]:
        return a[..., :offset, :]
    return a[...]


class UnownedCacheError(TypeError):
    """A cache holds something whose sharing cannot be reasoned about: it is copied (writer) or not shared (serve,
    adoption), never handed to two holders."""


_PLAIN = (type(None), bool, int, float, str, bytes, complex)


def _is_cache(value) -> bool:
    """A cache object, by its base class or its name (composite families such as DeepSeek's do not all subclass one)."""
    from mlx_vlm.models.cache import _BaseCache

    return isinstance(value, _BaseCache) or type(value).__name__.endswith("Cache")


def _own_value(v, name, offset, views, owner: str):
    """One attribute of a cache for ``own_cache``. A module function on purpose: a nested one that calls itself is a
    reference cycle through its own closure, and that cycle held the whole cache until a full collection -- one copy
    of the conversation's K/V kept per turn."""
    import mlx.core as mx

    if isinstance(v, mx.array):
        if not views:
            return v
        return _own_array(v, offset if name in ("keys", "values") else None)
    if isinstance(v, list):
        return [_own_value(x, name, offset, views, owner) for x in v]
    if type(v) is tuple:
        return tuple(_own_value(x, name, offset, views, owner) for x in v)
    if type(v) is dict:
        return {k: _own_value(x, name, offset, views, owner) for k, x in v.items()}
    if isinstance(v, (*_PLAIN, mx.Dtype)) or hasattr(v, "dtype"):
        return v
    if _is_cache(v):
        return own_cache(v, views=views)
    raise UnownedCacheError(f"{owner}.{name}: {type(v).__name__}")


def own_cache(cache, *, views=True):
    """``cache`` with its own object, state lists and offsets, over the same buffers (no copy), through every container
    (``CacheList.caches``, a composite's inner cache). ``views=False`` keeps the array objects themselves (and their spare
    capacity): for a row that takes an entry over, whose writers already hold views of their own. Raises ``UnownedCacheError``
    for a cell or attribute it does not know.

    A shallow copy is not enough: ``ArraysCache`` keeps its recurrent states in a list the GDN step assigns into, and a
    ``KVCache`` is written in place into its spare capacity. Whoever reads a checkpoint later (the SSD writer thread, a
    second request served from the same write) must own all of that."""
    from mlx_vlm.models.cache import KVCache

    if type(cache) in (
        list,
        tuple,
    ):  # a family's cell may be a bare container of caches
        return type(cache)(own_cache(c, views=views) for c in cache)
    if not _is_cache(cache) or not hasattr(cache, "__dict__"):
        raise UnownedCacheError(type(cache).__name__)
    offset = (
        int(cache.offset)
        if isinstance(cache, KVCache) and cache.keys is not None
        else None
    )

    cls: Any = type(cache)
    out = cls.__new__(cls)
    for name, value in cache.__dict__.items():
        out.__dict__[name] = _own_value(
            value, name, offset, views, type(cache).__name__
        )
    return out


def _owned_cells(cache_list, *, views=True) -> list | None:
    """``own_cache`` of every cell, or None when one of them cannot be owned."""
    try:
        return [own_cache(c, views=views) for c in cache_list]
    except UnownedCacheError as exc:
        _engagement.count("apc_unowned_cache")
        logger.info("APC: a cache cell is not shared (%s)", exc)
        return None


def _kv_cells(cells):
    """Every object holding K/V among ``cells``, through containers and composite caches."""
    for c in cells:
        if type(c) in (list, tuple):
            yield from _kv_cells(c)
            continue
        if getattr(c, "keys", None) is not None:
            yield c
            continue
        inner = getattr(c, "__dict__", {})
        for v in inner.values():
            if isinstance(v, (list, tuple)):
                yield from _kv_cells([x for x in v if _is_cache(x)])
            elif _is_cache(v):
                yield from _kv_cells([v])


def detach_for_writer(prompt_cache):
    """The cache as the SSD writer thread can serialize it, owned by the writer, with no copy of the K/V.

    The writer thread cannot evaluate a graph that belongs to the generating thread's stream: MLX raises
    "There is no Stream(gpu, N) in current thread" and the checkpoint is never written. It also must not read an object a
    row can still change: the recurrent state list, the offsets and the arrays themselves are the writer's own
    (``own_cache``), taken on the calling (MLX) thread when the write is queued, and evaluated here.
    """
    out = _owned_cells(prompt_cache)
    if out is None:  # fail closed: a real copy instead of shared buffers
        from mlx_vlm.apc_adapters import clone_cache_entry

        copies: list = []
        out = [
            clone_cache_entry(c, min_capacity_tokens=None, eval_targets=copies)
            for c in prompt_cache
        ]
        if any(c is None for c in out):
            raise UnownedCacheError("a cache cell can be neither owned nor copied")
    targets = [a for c in out for a in _arrays_of(c)]
    if targets:
        import mlx.core as mx

        mx.eval(targets)
    return out


@dataclass
class _Held:
    """What the SSD writer needs of a checkpoint that is not (or no longer) a HOT entry."""

    token_ids: tuple
    extra_hash: int
    prompt_cache: list


class _SpillingDict(collections.OrderedDict):
    """The exact-checkpoint table; LRU eviction (``popitem(last=False)``) spills to SSD."""

    def __init__(self, spill):
        super().__init__()
        self._spill = spill

    def popitem(self, last=True):
        key, entry = super().popitem(last)
        if not last:
            self._spill(key, entry)
        return key, entry


@dataclass
class Lookup:
    """One cache lookup: what a request found and where it came from."""

    prompt_len: int
    cached: int
    tier: str  # "ram" | "warm" | "ssd" | "none"
    ms: float
    t: float  # time.perf_counter() when the lookup finished
    device: str | None = None  # storage tier (volume name) of an ssd hit


def single_native_arrays_row(source):
    """A private native restore row with upstream merge's metadata reset.

    Return None for non-native or multi-row state. Views use separate array
    handles, so subsequent live cache mutation cannot change the restored source.
    This avoids ArraysCache.merge's zeros allocation and whole-row assignment.
    """
    from mlx_vlm.models.cache import ArraysCache

    if type(source) is not ArraysCache or any(
        a is not None and (not a.ndim or a.shape[0] != 1) for a in source.cache
    ):
        return None
    row = ArraysCache(len(source.cache))
    if source.empty():
        import mlx.core as mx

        # Upstream initializes zero padding for its one empty row.
        row.left_padding = mx.array([0])
    else:
        row.cache = [a.view(a.dtype) if a is not None else None for a in source.cache]
    return row


MATERIALIZE_BYTES = 512 << 20
# One checkpoint-grid step: a closer anchor saves nothing the grid does not. A larger floor thinned every
# earlier checkpoint of a conversation shorter than 16K, so a sibling prompt sharing its prefix re-prefilled it all.
ANCHOR_MIN_GAP = 2048
_BORN_KEEP = 4096
# Retained anchors may hold at most this share of the APC byte budget, and never more than
# this many bytes, counting only memory they own (rows viewed from a newer checkpoint are free).
ANCHOR_BUDGET_FRACTION = 0.15
ANCHOR_BUDGET_MAX_BYTES = 1 << 30
# Freed anchor buffers would sit in MLX's allocator pool and count in the process footprint
# until idle; give them back at once when at least this much was freed (a release walks
# every pooled buffer, which costs milliseconds on the follow-up's path).
RELEASE_FREED_BYTES = 1 << 30


def release_freed_buffers(freed_bytes: int) -> None:
    if freed_bytes >= RELEASE_FREED_BYTES:
        import mlx.core as mx

        mx.clear_cache()


def _index_fits(caches) -> bool:
    """``caches`` are the target's layers only, and only the first indexed one is read. Do not widen it: a draft
    head's index keeps two-axis positions that stand still inside a picture, which is right for the head and an alarm
    here (7 of 11 sound head cells would be dropped, review H107).

    Whether the block indexer of a restored state records its positions as the K/V holds them. Every indexed
    layer records the same windows, so the first one answers. A trim cuts the index to the K/V length, so a
    doubled window leaves the length right and shows in the positions: a text row's run one by one, a picture
    row's time axis never goes back."""
    import mlx.core as mx

    for cache in caches:
        positions = getattr(cache, "index_position_ids", None)
        if positions is None or positions.shape[-1] < 2:
            continue
        axes = positions.ndim == 3 and positions.shape[0] == 3
        line = (positions[0] if axes else positions).reshape(-1, positions.shape[-1])
        step = line[:, 1:] - line[:, :-1]
        return bool(mx.all(step >= 0 if axes else step == 1).item())
    return True


def thin_chain(chain: dict, end: int) -> list:
    """Keys of ``chain`` (key -> length) to keep before a checkpoint of length ``end``.

    A checkpoint is redundant when its two kept neighbours are closer than ``anchor_gap``:
    dropping it costs a branch between them less than that gap. The newest old checkpoint is
    judged against ``end`` only once a longer one exists, so a conversation growing by small
    steps accumulates anchors a gap apart instead of dropping each turn as it is superseded.
    """
    seq: list[tuple[int, int | None]] = [(0, None)]
    for key, n in sorted(chain.items(), key=lambda kv: kv[1]):
        seq.append((n, key))
        while len(seq) >= 3 and seq[-1][0] - seq[-3][0] < anchor_gap(seq[-1][0]):
            if seq[-2][1] is None:
                break
            del seq[-2]
    seq.append((end, None))
    while len(seq) >= 3 and seq[-1][0] - seq[-3][0] < anchor_gap(seq[-1][0]):
        if seq[-2][1] is None:
            break
        del seq[-2]
    return [key for _, key in seq if key is not None]


def superseded_prefixes(candidates, length, protected) -> tuple[list, Any]:
    """``(drop, keep)`` among the checkpoints that are prefixes of a longer one, for a cache that cannot be cut back:
    ``protected`` keys are never dropped, and the longest of the rest stays (an edited or regenerated turn, or a second
    conversation on the same opening, restores it). The one rule of the SSD supersede and of an eviction's "covered".
    """
    free = [h for h in candidates if h not in protected]
    if not free:
        return [], None
    keep = max(free, key=length)
    return [h for h in free if h != keep], keep


def anchor_gap(length: int) -> int:
    """Smallest distance an earlier checkpoint must lie below the next kept one to be kept."""
    return max(ANCHOR_MIN_GAP, length // 3)


def materialize(target_lists, limit_bytes: int = MATERIALIZE_BYTES) -> None:
    """Evaluate the arrays of several checkpoints in groups of about ``limit_bytes``.

    Targets are in layer order and the checkpoints of one request share their layers, so
    position i of every list is the same layer: evaluating a few layers at a time lets the
    live buffers each copy pinned go before the next layer's copy is made. Groups are sized
    by bytes so a small cache is one evaluation (each one is a GPU synchronization).
    """
    import mlx.core as mx

    width = max((len(t) for t in target_lists), default=0)
    batch, size = [], 0
    for i in range(width):
        for t in target_lists:
            if i < len(t):
                batch.append(t[i])
                size += t[i].nbytes
        if size >= limit_bytes:
            mx.eval(batch)
            batch, size = [], 0
    if batch:
        mx.eval(batch)


SHARE_MAX_TAIL = 4096


def prefix_cache_refusal(language_model) -> str | None:
    """Why the prefix cache cannot serve this model's caches, or None when every component can.

    Two checks. The grouped plan says every component has a capability: windowed (``RotatingKVCache``: window,
    absolute offset and ring index), compressed-pooling (``PoolingCache``) and composite caches snapshot their full
    native state, so a checkpoint restores bit-exactly at the position it was taken; a sliding window is not a
    reason to refuse. A capability is a class label, not a working copy: mlx-lm's own ``RotatingKVCache`` (gemma3
    text) is labelled windowed but has no ``meta_state``, so every store of it fails. So one fresh cache of each
    class is cloned through the clone every store uses, and a class that does not clone refuses the model here
    instead of failing at each request.
    """
    from mlx_vlm.apc import model_apc_plan
    from mlx_vlm.apc_adapters import clone_cache_entry

    if not model_apc_plan(language_model).restorable:
        return "a cache component has no snapshot / restore contract"
    lm = getattr(language_model, "language_model", language_model)
    make_cache = getattr(lm, "make_cache", None) or getattr(
        language_model, "make_cache", None
    )
    if not callable(make_cache):
        return None  # the plan built the default layout itself; nothing else to probe
    probed: set[type] = set()
    for entry in make_cache():
        if type(entry) in probed:
            continue
        probed.add(type(entry))
        try:
            clone = clone_cache_entry(entry, min_capacity_tokens=None, eval_targets=[])
        except Exception as exc:  # noqa: BLE001
            return f"{type(entry).__name__} cannot be snapshotted ({exc!r})"
        if clone is None:
            return f"{type(entry).__name__} cannot be snapshotted"
    return None


def prefix_cache_admitted(language_model) -> bool:
    """Whether every cache component of the model can be snapshotted and restored (``prefix_cache_refusal``)."""
    return prefix_cache_refusal(language_model) is None


def _extra_defer_types() -> tuple:
    """Cache classes (beyond the stock ones) whose checkpoints are captured lazily too: Flash-Next's
    ``QSAKVCache`` (K/V plus the QSA indexer keys, positions and block summaries). Upstream's
    ``clone_cache_entry`` copies it through its state / meta_state contract, the same function the
    synchronous store uses, so the stored bits are identical; only when the copy runs differs."""
    from .arch import registry

    return tuple(registry.collect("defer_cache_types"))


def _qsa_alias_seg_min() -> int:
    """The family-declared QSA two-segment threshold: the arch packages' ``defer_alias_seg_min`` hooks via
    ``registry.collect`` (the Qwen4 declaration reads ``qsa_index_capacity.seg_min``), at or above which a
    decode append goes into the separate ``seg_tail`` buffer, so the prefix K/V buffer a capture view pins
    is never written in place. The most conservative (largest) declaration wins; no family declaring the hook
    falls back to the constant."""
    try:
        from .arch import registry

        values = registry.collect("defer_alias_seg_min")
        return max(int(v) for v in values) if values else 4096
    except Exception:
        return 4096


def _mark_pinned_buffer(view, source) -> None:
    """Record on an aliased checkpoint cell what it keeps alive: ``source``'s whole K/V buffers (rows of capacity and
    headroom included), not the rows it views. The prefix cache bills that once per buffer, so an entry that outlives its
    row (an anchor) is evicted for the memory it really holds. Named by the array object and its shape: a row that moved
    to a new buffer is a new name."""
    k, v = getattr(source, "_k", None), getattr(source, "_v", None)
    if k is None or v is None:
        return
    name = (id(k), tuple(k.shape))
    seen = source.__dict__.get("_yunshu_buffer")
    if seen is None or seen[0] != name:
        # plain values only: ``own_cache`` copies these with the cell and refuses what it does not know
        seen = source.__dict__["_yunshu_buffer"] = (name, uuid.uuid4().hex)
    view.__dict__["_yunshu_root"] = (seen[1], int(k.nbytes) + int(v.nbytes))


def _carry_mark(mine, theirs) -> None:
    """``mine`` now views ``theirs``'s buffers: it keeps alive what ``theirs`` does, and nothing of its own old one."""
    marks = getattr(mine, "__dict__", None)
    if marks is None:
        return
    marks.pop("_yunshu_root", None)
    root = getattr(theirs, "__dict__", {}).get("_yunshu_root")
    if root is not None:
        marks["_yunshu_root"] = root


def _pinned_beyond_views(cache, kv_share, pinned_roots) -> int:
    """Bytes the aliased cells of ``cache`` (key -> entry) keep alive beyond what is billed for them already, each buffer
    once. ``kv_share`` entries are billed nothing for their K/V (``_share_accounting``), and a root of
    ``pinned_roots`` (root -> bytes) is billed there for the rows of a buffer its sharers mark."""
    sizes: dict = {}
    billed: dict = {}
    of_root: dict = {}
    for key, entry in cache.items():
        share = kv_share.get(key)
        for c in entry.prompt_cache:
            root = getattr(c, "__dict__", {}).get("_yunshu_root")
            k, v = getattr(c, "_k", None), getattr(c, "_v", None)
            if root is None or k is None or v is None:
                continue
            token, size = root
            sizes[token] = size
            if share is None:
                billed[token] = billed.get(token, 0) + int(k.nbytes) + int(v.nbytes)
            elif share[0] in pinned_roots:
                of_root.setdefault(share[0], set()).add(token)
    extra = {t: max(0, size - billed.get(t, 0)) for t, size in sizes.items()}
    total = sum(extra.values())
    for root, tokens in of_root.items():
        total -= min(pinned_roots[root], sum(extra[t] for t in tokens))
    return int(max(0, total))


def _cache_buffers(value, seen: set, leaves: set) -> int:
    """Adds the ids of the arrays ``value`` reaches to ``leaves`` and returns how many it added.

    The walk of ``mlx_vlm.models.cache.cache_nbytes`` counting objects instead of bytes. The two differ
    where it matters: ``cache_nbytes`` stops at a cache's own ``nbytes``, which is right for bytes and
    wrong for a count, because one 64-layer K/V cache is many Metal buffers. So this walks into
    ``state`` / ``meta_state`` down to the arrays themselves.

    Two sets, because they answer different questions. ``seen`` is the walk's own memo — the same cache
    object reached twice is not entered twice — and it holds the containers on the way down, which are
    Python objects and not buffers. ``leaves`` is what Metal is counted in: the array ids only, so a
    K/V buffer several checkpoints alias (``_alias_or_clone``) is added once for the whole cache.
    Counting ``len(seen)`` instead would report a number of Python objects, several times the buffers.
    """
    if value is None:
        return 0
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, dict):
        return sum(_cache_buffers(v, seen, leaves) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_cache_buffers(v, seen, leaves) for v in value)
    state = getattr(value, "state", None)
    if state is not None:
        return _cache_buffers(state, seen, leaves) + _cache_buffers(
            getattr(value, "meta_state", None), seen, leaves
        )
    if id(value) in leaves:
        return 0
    leaves.add(id(value))
    return 1


def _alias_or_clone(c, *, min_capacity_tokens, eval_targets, alias: bool = False):
    """Capture one deferred-checkpoint component, aliasing the append-frozen K/V buffers instead of
    copying them (READY-T3 item 4: the APC prefill clone/store transient).

    The deferred copy path deep-copies the whole state tree (``clone_cache_entry`` -> ``_snapshot_tree``
    -> ``_copy_array``): at a 195K context that is ~3.9 GiB of K/V copies materialized at flush while
    the row's own caches are still alive, so the APC side of the process holds source AND copy for the
    whole reply (production 12-10: ``arrays copied 4977 MiB`` per follow-up turn, peak 95.7 GiB at
    200K+ with two conversations). For a ``QSAKVCache`` at a segmented offset the K/V buffers are
    append-frozen once the prefill-end capture is taken: decode appends write the separate tail buffer
    (``update_segments``), every merge and every growth rebinds to a fresh buffer (``_seg_merge``,
    ``KVCache.update_and_fetch``), and the base in-place append only ever writes rows at or beyond the
    offset the view was taken at -- so the checkpoint can hold views of the K/V buffers. The entry pins
    the same bytes a copy would pin, but ``materialize`` allocates nothing extra (peak-active drops by
    the K/V copy size) and no copy kernels run.

    The indexer arrays are COPIED, not aliased: their managed backing buffers are written in place on
    every decoded token, and a retained view would make MLX copy-on-write duplicate the whole buffer
    per step. Block summaries and positions ride along with the indexer copy. Everything else -- any
    other cache family, an offset below the segment threshold, a multi-row or left-padded cache, an
    empty state, or any surprise in the state tree -- falls back to the upstream clone, so the stored
    bits are identical either way; aliasing only changes when and how the bytes are captured.
    """
    from mlx_vlm.apc_adapters import (
        _copy_array,
        clone_cache_entry,
        reserve_checkpoint_capacity,
    )

    def _fallback():
        return clone_cache_entry(
            c, min_capacity_tokens=min_capacity_tokens, eval_targets=eval_targets
        )

    if not alias:
        # the MTP head caches ride at the tail of a checkpoint and ARE trimmed during decode
        # (flashnext._sync / mtp_head._rollback), and a trim lowers the offset without rebinding
        # the buffer -- a later append would write in place inside a captured view's rows. Only
        # the row's own caches (never trimmed in decode) are flagged aliasable by the caller.
        return _fallback()
    try:
        if type(c) not in _extra_defer_types():
            return _fallback()
        state = c.state
        if not isinstance(state, tuple) or len(state) < 2:
            return _fallback()
        keys, values = state[0], state[1]
        if keys is None or values is None:
            return _fallback()
        offset = int(getattr(c, "offset", 0) or 0)
        if (
            getattr(keys, "ndim", 0) != 4
            or int(keys.shape[0]) != 1
            or offset < _qsa_alias_seg_min()
            or getattr(c, "left_padding", None) is not None
        ):
            return _fallback()
        import mlx.core as mx

        detached: list = [keys, values]
        local_targets: list = [keys, values]
        for extra in state[2:]:
            if isinstance(extra, mx.array):
                copied = _copy_array(extra)
                detached.append(copied)
                local_targets.append(copied)
            else:
                detached.append(extra)
        out = cast(Any, type(c)).__new__(type(c))
        out.state = tuple(detached)
        out.meta_state = c.meta_state
        reserve_checkpoint_capacity(
            out, min_capacity_tokens=min_capacity_tokens, eval_targets=local_targets
        )
        eval_targets.extend(local_targets)
        _engagement.count("apc_checkpoint_component_aliased")
        _mark_pinned_buffer(out, c)
        return out
    except Exception:
        return _fallback()


def _stub_fork_rows(snapshot, targets: list) -> None:
    """Drop a fork point's K/V captures: its rows are the tip's, taken as views at the flush.

    A deferred capture is lazy, so it pins the live cache's buffer as it was at capture until the flush; a fork point captured
    mid-prefill of a 120K prompt pinned 5-7 GiB each (27B: peak 76 GB instead of 53). Only the recurrent state is kept."""
    from mlx_vlm.models.cache import KVCache

    qsa = _extra_defer_types()
    for c in snapshot:
        names: tuple[str, ...] | None = None
        if type(c) is KVCache and c.keys is not None and c.values is not None:
            names = ("keys", "values")
        elif qsa and type(c) in qsa and c.keys is not None:
            names = ("keys", "values", "index_keys", "index_position_ids")
        if names is None or any(getattr(c, n, None) is None for n in names):
            continue
        c._fork_rows = int(c.keys.shape[-2])
        own = {id(getattr(c, n)) for n in names}
        targets[:] = [t for t in targets if id(t) not in own]
        for n in names:
            setattr(c, n, None)


def _fork_unresolved(snapshot) -> bool:
    return any(getattr(c, "_fork_rows", None) is not None for c in snapshot)


def _view_fork_stub(mine, theirs, views: list) -> int | None:
    """Fill a stubbed fork layer with views of the donor's rows. The bytes viewed, or None when the donor cannot supply them."""
    rows = getattr(mine, "_fork_rows", None)
    if rows is None or type(theirs) is not type(mine):
        return None
    names = ["keys", "values"]
    if hasattr(mine, "index_keys"):
        names += ["index_keys", "index_position_ids"]
    if any(getattr(theirs, n, None) is None for n in names):
        return None
    axis = {"keys": -2, "values": -2, "index_keys": 1, "index_position_ids": -1}
    if any(getattr(theirs, n).shape[axis[n]] < rows for n in names):
        return None
    done = 0
    for n in names:
        a = getattr(theirs, n)
        if axis[n] == -2:
            v = a[..., :rows, :]
        elif axis[n] == 1:
            v = a[:, :rows]
        else:
            v = a[..., :rows]
        setattr(mine, n, v)
        views.append(v)
        done += int(v.nbytes)
    del mine._fork_rows
    _carry_mark(mine, theirs)
    return done


def _share_qsa_rows(
    mine, theirs, targets: list, views: list, acct: list | None = None
) -> bool:
    """Flash-Next ``QSAKVCache``: the shorter checkpoint's K/V rows AND indexer rows (keys and
    positions, written once per position like K/V) become views of the longer one's, so the prefix
    is copied once. The block summaries stay the shorter checkpoint's own copy. True when handled."""
    qsa = _extra_defer_types()
    if not qsa or type(mine) not in qsa or type(theirs) is not type(mine):
        return False
    arrays = (
        mine.keys, mine.values, mine.index_keys, mine.index_position_ids,
        theirs.keys, theirs.values, theirs.index_keys, theirs.index_position_ids,
    )  # fmt: skip
    if any(a is None for a in arrays):
        return True  # nothing shared, and the generic KVCache branch must not run on it
    rows = int(mine.keys.shape[-2])
    if (
        mine.values.shape[-2] != rows
        or theirs.keys.shape[-2] < rows
        or theirs.values.shape[-2] < rows
        or mine.keys.shape[:-2] != theirs.keys.shape[:-2]
        or mine.keys.dtype != theirs.keys.dtype
        or int(mine.index_keys.shape[1]) != rows
        or int(theirs.index_keys.shape[1]) < rows
        or int(mine.index_position_ids.shape[-1]) != rows
        or int(theirs.index_position_ids.shape[-1]) < rows
        or mine.index_keys.dtype != theirs.index_keys.dtype
        or mine.index_keys.shape[0] != theirs.index_keys.shape[0]
        or mine.index_keys.shape[2:] != theirs.index_keys.shape[2:]
        or mine.index_position_ids.shape[:-1] != theirs.index_position_ids.shape[:-1]
    ):
        return True
    own = {id(a) for a in arrays[:4]}
    targets[:] = [t for t in targets if id(t) not in own]
    mine.keys = theirs.keys[..., :rows, :]
    mine.values = theirs.values[..., :rows, :]
    mine.index_keys = theirs.index_keys[:, :rows]
    mine.index_position_ids = theirs.index_position_ids[..., :rows]
    _carry_mark(mine, theirs)
    views += [mine.keys, mine.values, mine.index_keys, mine.index_position_ids]
    if acct is not None:  # (bytes now viewed, bytes of the donor's buffers)
        acct.append(
            (
                sum(int(a.nbytes) for a in views[-4:]),
                sum(int(a.nbytes) for a in arrays[4:]),
            )
        )
    return True


def share_prefix_rows(
    pending,
    max_tail: int = SHARE_MAX_TAIL,
    unbounded=None,
    shared_out: list | None = None,
    stored_donor=None,
) -> list:
    """Make a shorter checkpoint's K/V rows views of a longer one's of the same request.

    A later checkpoint holds the earlier one's rows unchanged (K/V rows are written once, in
    order), so its first ``m`` rows ARE the earlier checkpoint's: the earlier one is stored
    as views of them and its own copy is never made. Same bits, one physical buffer. The
    longer checkpoint's buffer stays alive while a view of it does, so only checkpoints at
    most ``max_tail`` tokens apart share (that bounds what a surviving view can pin beyond
    its own size). Recurrent state differs per position and is never shared. Returns the
    views to evaluate once the longer checkpoint's arrays exist. ``unbounded(tokens)``: a checkpoint (an interior fork point) that shares with a
    longer one however far below it: its rows are the tip's, so it costs only its recurrent state.
    ``shared_out`` receives ``(short tokens, donor tokens, extra_hash, viewed bytes, donor K/V bytes)`` per
    checkpoint made of views, for the manager's resident accounting. ``stored_donor(tokens, extra_hash, generation)``:
    for an unbounded checkpoint with no longer one in this batch, a longer checkpoint of the same prompt that is
    already stored (the prompt-end tips are stored during prefill, the fork points flush later), as a pending-shaped tuple.
    """
    from mlx_vlm.models.cache import KVCache

    views: list = []
    for short in pending:
        tokens, snapshot, extra_hash, targets, generation = short[:5]
        n = len(tokens)
        donors = [
            p
            for p in pending
            if p is not short
            and p[2] == extra_hash
            and p[4] == generation
            and len(p[0]) - n > 0
            and (
                len(p[0]) - n <= max_tail
                or (unbounded is not None and unbounded(tokens))
            )
            and p[0][:n] == tokens
        ]
        if not donors and stored_donor is not None and unbounded is not None:
            if unbounded(tokens):
                found = stored_donor(tokens, extra_hash, generation)
                donors = [found] if found is not None else []
        if not donors:
            continue
        donor = max(donors, key=lambda p: len(p[0]))
        viewed = 0
        qsa_acct: list = []
        for mine, theirs in zip(snapshot, donor[1], strict=False):
            if getattr(mine, "_fork_rows", None) is not None:
                got = _view_fork_stub(mine, theirs, views)
                if got is not None:
                    viewed += got
                continue
            if _share_qsa_rows(mine, theirs, targets, views, qsa_acct):
                continue
            if type(mine) is not KVCache or type(theirs) is not KVCache:
                continue
            if mine.keys is None or theirs.keys is None or mine.values is None:
                continue
            rows = mine.keys.shape[-2]
            if (
                mine.values.shape[-2] != rows
                or theirs.keys.shape[-2] < rows
                or theirs.values.shape[-2] < rows
                or mine.keys.shape[:-2] != theirs.keys.shape[:-2]
                or mine.keys.dtype != theirs.keys.dtype
            ):
                continue
            own = {id(mine.keys), id(mine.values)}
            targets[:] = [t for t in targets if id(t) not in own]
            mine.keys = theirs.keys[..., :rows, :]
            mine.values = theirs.values[..., :rows, :]
            views += [mine.keys, mine.values]
            viewed += mine.keys.nbytes + mine.values.nbytes
        viewed += sum(v for v, _ in qsa_acct)
        if viewed and shared_out is not None:
            root = sum(r for _, r in qsa_acct) + sum(
                c.keys.nbytes + c.values.nbytes
                for c in donor[1]
                if type(c) is KVCache and c.keys is not None and c.values is not None
            )
            shared_out.append((tokens, donor[0], extra_hash, viewed, root))
    return views


def recurrent_state_finite(prompt_cache) -> bool:
    """False when any floating recurrent-state array of ``prompt_cache`` holds inf or nan.

    One fused reduction and one host sync per checkpoint store (never per token); dense KV
    layers are not inspected. Every store reaches here through ``flush_deferred_checkpoints``,
    which runs after the first emitted token and ``materialize``s the snapshot first, so the
    read is of already-evaluated arrays and adds nothing to TTFT."""
    import mlx.core as mx
    from mlx_vlm.models.cache import ArraysCache

    checks = [
        mx.isfinite(a).all()
        for c in prompt_cache or ()
        if isinstance(c, ArraysCache)
        for a in (getattr(c, "cache", None) or ())
        if a is not None and mx.issubdtype(a.dtype, mx.floating)
    ]
    if not checks:
        return True
    return bool(mx.all(mx.stack(checks)).item())


def require_finite_recurrent_state(prompt_cache, *, tokens: int | None = None) -> None:
    """Raise ``NonFiniteStateError`` when ``prompt_cache`` holds a non-finite recurrent state."""
    if not recurrent_state_finite(prompt_cache):
        raise NonFiniteStateError(
            f"non-finite recurrent state in a {tokens}-token cache", tokens=tokens
        )


class _Coordinator(APCCoordinator):
    """Checkpoint positions: the prompt end, one interval boundary, the end of the system turn."""

    # Dense block restores intentionally reject media prefixes upstream. A media
    # lane instead snapshots every layer at one text-only suffix boundary, just
    # like the recurrent/windowed plans, retaining the original position state.
    media_checkpoint = False

    @property
    def strategy(self):
        strategy = super().strategy
        # a plain-KV model stores exact checkpoints (the round driver restores checkpoints only) on every family, text or VLM
        return "checkpoint" if strategy == "block" else strategy

    @property
    def legacy_mode(self):
        return "exact" if self.strategy == "checkpoint" else self.strategy

    def checkpoint_len(self, token_ids, media_token_ids):
        n = super().checkpoint_len(token_ids, media_token_ids)
        if not self.manager.aligned_points:
            return n
        return self._aligned_media_safe(token_ids, n, media_token_ids)

    def _aligned_media_safe(self, token_ids, n, media_token_ids):
        """Largest 64-aligned point <= ``n`` that cuts no media span: a split-invariant
        prefill resumes only at aligned points, and the unaligned plan's move past an
        image would leave the point unaligned."""
        if n <= 0:
            return 0
        media_end = _media_end(token_ids, media_token_ids)
        while n > 0:
            aligned = self.manager.align_prefill_boundary(n)
            if not media_end:
                return aligned
            safe = _behind_media(aligned, media_end, aligned)
            if safe == aligned:
                return aligned
            n = safe
        return 0

    def _bump_req_gen(self) -> None:
        """Invalidate the ``_request_state`` memo. Called AFTER the dict changed: a memo written
        between a bump and its mutation would carry the old state under the new generation."""
        self.__dict__["_req_gen"] = self.__dict__.get("_req_gen", 0) + 1

    def _request_state(self, full_ids):
        """(store opted out, queued policy) of the prompt being prefilled.

        Both are dict probes keyed by the whole prompt (two O(P) hashes and an O(P) tuple compare), and a
        stride-mode prefill asks once per stride boundary: memoized on the prompt object and invalidated by
        every ``set_request`` / ``release_request`` / ``set_store_off`` / ``release_store_off``."""
        gen = self.__dict__.get("_req_gen", 0)
        memo = self.__dict__.get("_req_memo")
        if memo is not None and memo[0] is full_ids and memo[1] == gen:
            return memo[2], memo[3]
        off = tuple(full_ids) in self.__dict__.get("_store_off", ())
        policy = self.request(full_ids)
        self.__dict__["_req_memo"] = (full_ids, gen, off, policy)
        return off, policy

    def store_declines(self, length: int, ids=None) -> bool:
        """True when ``store_checkpoint`` would refuse a checkpoint of ``length`` tokens before copying
        anything: not aligned, the request opted out, or not one of the plan's store points. Costs no
        token copy or hash, so the driver can ask at every stride boundary (``ids``: the request key
        when no plan was begun for this prompt)."""
        if (
            self.manager.aligned_points
            and not self.manager.on_alignment(length)
            and not self.manager.has_tail_cut_length(length)
        ):
            return True
        full_ids = getattr(self, "_current_ids", None)
        if full_ids is None:
            full_ids = ids
        if full_ids is None:
            return False
        off, policy = self._request_state(full_ids)
        if off:
            return True
        if policy is not None:
            forks = self.__dict__.get("_policy_forks")
            if (
                forks is not None
                and length in forks[1]
                and (forks[0] is full_ids or forks[0] == full_ids)
            ):
                return False
            return length not in {n for n, _ in policy.get("writes", policy["points"])}
        return (
            bool(getattr(self, "_split_lengths", False))
            and length not in self._store_lengths
        )

    def set_request(self, token_ids, policy):
        if policy is None:
            return
        # Bounded by live queued/prefilling rows, not a lossy LRU of active
        # descriptors. Identical tokens may have different write/retention intent.
        policies = self.__dict__.setdefault("_requests", {})
        policies.setdefault(tuple(token_ids), collections.deque()).append(policy)
        self._bump_req_gen()

    def set_store_off(self, token_ids):
        """A request with these tokens opted out of storing (``X-Yunshu-Cache-Store: off``).

        Kept apart from the per-request policy on purpose: the policy changes the checkpoint
        plan (and with it the prefill split points), this must not. Lookup and the plan are
        exactly an ordinary request's; only ``store_checkpoint`` is refused. Identical
        prompts in flight at once share the opt-out (a store skipped, never a wrong one)."""
        counts = self.__dict__.setdefault("_store_off", {})
        key = tuple(token_ids)
        counts[key] = counts.get(key, 0) + 1
        self._bump_req_gen()

    def release_store_off(self, token_ids):
        counts = self.__dict__.get("_store_off", {})
        key = tuple(token_ids)
        left = counts.get(key, 0) - 1
        if left > 0:
            counts[key] = left
        else:
            counts.pop(key, None)
        self._bump_req_gen()

    def request(self, token_ids):
        pending = self.__dict__.get("_requests", {}).get(tuple(token_ids))
        return pending[0] if pending else None

    def release_request(self, token_ids, policy):
        policies = self.__dict__.get("_requests", {})
        tokens = tuple(token_ids)
        pending = policies.get(tokens)
        if pending is None:
            return
        for i, queued in enumerate(pending):
            if queued is policy:
                del pending[i]
                break
        if not pending:
            policies.pop(tokens, None)
        self._bump_req_gen()

    def lookup(self, token_ids, **kwargs):
        # ownership of the manager-level _last_hit slot: the salt this row's lookup uses — the
        # manager writes the slot with this same value — so _hit_len consumes the slot only for
        # the salt this coordinator's own lookup ran under (SPEC-22 item 3)
        self._lookup_extra = int(kwargs.get("extra_hash", 0) or 0)
        # set by the driver, not an argument: the upstream coordinator takes none
        target = self.__dict__.get("target_layers")
        # everything a lookup does outside the parts the log already names (dtail, points, probe,
        # exact, touch) has a name of its own, so a lookup the log cannot explain can be explained
        # from the next line (SPEC-131 item 5: 1.3 s of a 357K-token lookup had none)
        with hit_stages.stage("policy"):
            policy = self.request(token_ids)
        if not policy or not self.is_checkpoint:
            find = self._lookup_canonical
        else:
            find = functools.partial(self._lookup_planned, policy)
        self.manager.__dict__["_last_lookup_key"] = None
        standing = self.manager.__dict__.get("_standing")
        hit = self._lookup_choosing(token_ids, find, **kwargs)
        # ``fits`` reads the restored state's indexer on the device (one sync): named, because it is
        # the last thing a lookup does and it was in no part
        with hit_stages.stage("fits"):
            fits = hit is None or _index_fits((hit.get("warm_cache") or ())[:target])
        if hit is not None and not fits:
            self._drop_misindexed(token_ids, hit)
            return None
        if hit is not None and hit.get("warm_cache") is not None:
            # SSD restores may publish a shortened RAM promotion as well as
            # borrowing the longer on-disk source. Both carry the same poison.
            self._remember_checkpoint(
                token_ids[: int(hit["prefix_len"])], self._lookup_extra
            )
            key = self.manager.__dict__.get("_last_lookup_key")
            if hit.get("standing") and standing is not None:
                self._remember_checkpoint(standing[0], standing[2])
            elif key is not None:
                self.__dict__.setdefault("_quarantine_keys", set()).add(key)
        return hit

    def _drop_misindexed(self, token_ids, hit: dict) -> None:
        """A restored state whose indexer does not follow its K/V (a row under the indexer's dense budget once
        recorded its keys twice beside a longer one): a miss, and the entry goes, from RAM and from disk, so the
        conversation is prefilled once and stored right again."""
        n = int(hit["prefix_len"])
        manager = self.manager
        manager.retract_lookup(n)
        key = _sequence_hash(
            tuple(token_ids[:n]), int(hit.get("extra_hash", 0)), manager.block_size
        )
        with manager.lock:
            manager._exact_cache.pop(key, None)
        with manager._plock:
            manager._born.pop(key, None)
            manager._anchors.pop(key, None)
            manager._anchor_sig.pop(key, None)
        path = getattr(manager.disk, "_exact_index", {}).get(key)
        if path is not None:
            manager.disk.quarantine(path, "its indexer does not follow its K/V")
        _engagement.count("apc_index_mismatch")
        fallbacks.record("apc_index_mismatch", f"{n} tokens: prefilled again")
        logger.warning(
            "APC: a %d-token entry's indexer does not follow its K/V; dropped", n
        )

    def _lookup_choosing(self, token_ids, find, **kwargs):
        """One choice among every source. The previous reply's cache is a candidate: when some tier (RAM, warm,
        SSD, the writer's memory) holds more of this prompt, ``find`` runs with that length as its floor, and the
        reply cache is taken unless it restored something longer (a reply stored by an older turn must not hide the
        checkpoints of the later ones, and one the plan refuses must not cost the reply cache)."""
        with hit_stages.stage("dtail"):
            reply = self._reply_length(token_ids, **kwargs)
        # ``choose`` is what the reply cache costs beside the candidate search itself: the search
        # runs inside ``_longer_than`` and its own parts are named there, so it stays out of here
        with hit_stages.stage("choose"):
            held = bool(reply) and self._held_beyond(token_ids, reply, **kwargs)
        if held:
            floor = max(int(kwargs.get("safe_lookup_min", 0) or 0), reply)
            hit = self._longer_than(reply, find, token_ids, floor, kwargs)
            if hit is not None:
                with hit_stages.stage("choose"):
                    self._retire_standing()
                return hit
        with hit_stages.stage("dtail"):
            tail = self._lookup_decode_tail(token_ids, **kwargs)
        return tail if tail is not None else find(token_ids, **kwargs)

    def _longer_than(self, reply: int, find, token_ids, floor: int, kwargs):
        """``find`` above the reply cache's length. Anything that is not strictly longer (nothing, or the reply's own
        copy at the writer) leaves no trace: the reply cache then answers this lookup, and one lookup is one record."""
        m = self.manager
        misses, none_hits = m.stats.misses, m.tier_hits["none"]
        last = m.lookups[-1] if m.lookups else None
        hit = find(token_ids, **{**kwargs, "safe_lookup_min": floor})
        if hit is not None and hit.get("prefix_len", 0) > reply:
            return hit
        if hit is not None:
            m.retract_lookup(int(hit.get("prefix_len", 0)))
        with m.lock:
            m.stats.misses = misses
        m.tier_hits["none"] = none_hits
        while m.lookups and m.lookups[-1] is not last and m.lookups[-1].tier == "none":
            m.lookups.pop()
        return None

    def _held_beyond(self, token_ids, n: int, **kwargs) -> bool:
        """Whether something of more than ``n`` tokens of this prompt is worth asking for (metadata only): a checkpoint
        in RAM or at the writer, or one on the SSD that saves more prefill than reading it costs."""
        m = self.manager
        extra = int(kwargs.get("extra_hash", 0) or 0)
        maximum = len(token_ids) - 1
        if m.probe_exact_length(token_ids, extra, maximum, n, include_disk=False):
            return True
        disk = m.disk
        if disk is None:
            return False
        if (
            isinstance(disk, SpillDiskStore)
            and disk.serveable_prefix_write(token_ids, extra, n, maximum) is not None
        ):
            return True
        found = disk.find_exact_prefix(
            token_ids,
            extra_hash=extra,
            max_prefix_tokens=maximum,
            min_prefix_tokens=n,
            block_size=m.block_size,
        )
        if found is None:
            return False
        if not isinstance(disk, SpillDiskStore):
            return True
        # the price matters only while the reply cache itself costs nothing to resume (standing, or in RAM)
        standing = m.__dict__.get("_standing") is not None
        if not standing and not m.probe_exact_length(
            token_ids, extra, n, n - 1, include_disk=False
        ):
            return True
        return disk.worth_reading(found[0], found[1] - n)

    def _standing_for_this_row(self):
        """The standing reply cache, which is a person's conversation waiting for its next turn: a background row
        neither resumes it nor throws it away (B-541)."""
        return None if on_background_row() else self.manager.__dict__.get("_standing")

    def _retire_standing(self) -> None:
        """A longer checkpoint won: the standing reply cache's buffers go to the restore pool."""
        standing = self._standing_for_this_row()
        if standing is None:
            return
        self.manager._standing = None
        from .kernels.buffer_cache import offer_restore_buffers

        offer_restore_buffers(standing[1])

    def _standing_reach(self, token_ids, **kwargs) -> tuple[int, int]:
        """(tokens the standing reply cache shares with this prompt, tokens of it that can resume in place:
        all, a cut of plain attention rows, or 0)."""
        tokens, rows, salt = self.manager._standing
        n = len(tokens)
        if tuple(token_ids[:n]) == tokens:  # the usual follow-up: one comparison in C
            same = n
        else:
            same = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(tokens, token_ids, strict=False))
                    if a != b
                ),
                min(n, len(token_ids)),
            )
        if salt != int(kwargs.get("extra_hash", 0) or 0):
            return same, 0
        if same == n and n < len(token_ids) and kwargs["suffix_is_text_only"](n):
            return same, n
        # the reply was re-tokenized differently past ``same`` (code replies often are): its keys up to there are
        # still the prompt's, so the rows resume in place cut to that length (a plain attention cache needs no
        # trim, the follow-up's prefill overwrites the rest). Any cut is lossless; a shorter head than the
        # exact-cache minimum is not reused (same rule as a stored checkpoint: a tiny shared head would split a
        # cold prompt's prefill)
        if (
            self.manager.exact_cache_min_tokens <= same < min(n, len(token_ids))
            and _plain_kv_rows(rows)
            and kwargs["suffix_is_text_only"](same)
        ):
            return same, same
        return same, 0

    def _stored_replies(self, token_ids, **kwargs):
        """Lengths of the stored reply caches this prompt starts with, longest first."""
        extra_hash = int(kwargs.get("extra_hash", 0) or 0)
        tails = self.manager.__dict__.get("_decode_tail_lengths", {})
        whole = None
        for n, last, digest in sorted(tails.get(extra_hash, ()), reverse=True):
            if n >= len(token_ids) or not kwargs["suffix_is_text_only"](n):
                continue
            if int(token_ids[n - 1]) != last:
                continue
            if whole is None:
                whole = ids_array(token_ids)
            if (
                _sequence_hash(
                    whole[:n] if whole is not None else tuple(token_ids[:n]),
                    extra_hash,
                    self.manager.block_size,
                )
                == digest
            ):  # else another prompt: its stored reply cache is not this prompt's prefix
                yield n

    def _reply_length(self, token_ids, **kwargs) -> int:
        """Length of the reply cache ``_lookup_decode_tail`` would resume, restoring nothing (0: none)."""
        if self._standing_for_this_row() is not None:
            # comparing this prompt against the standing reply's ids, over the whole prompt
            with hit_stages.stage("reach"):
                reach = self._standing_reach(token_ids, **kwargs)[1]
            if reach:
                return reach
        # one digest of the prompt's first n tokens per stored reply
        with hit_stages.stage("digests"):
            found = next(self._stored_replies(token_ids, **kwargs), 0)
        return found

    def _lookup_planned(self, policy, token_ids, **kwargs):
        """The longest checkpoint this request's plan may restore."""
        with hit_stages.stage("points"):
            points = self.checkpoint_lengths(token_ids, set(), begin=False)
        with hit_stages.stage(
            "array"
        ):  # the prompt as one array; every probe hashes a view of it
            whole = ids_array(token_ids)
        candidates = policy.get("lookup_points", [n for n, _ in policy["points"]])
        maximum = max(candidates, default=0)
        extra_hash = kwargs["extra_hash"]
        minimum = kwargs.get("safe_lookup_min", 0)

        def acceptable(n, key):
            # Restoring at a noncanonical point, or from a different earlier
            # split plan, changes the hybrid recurrence's numerical spans.
            signature = tuple(p for p in points if p < n and p % 2048)
            return (
                (n in candidates or key in self.manager.__dict__.get("_tail_keys", ()))
                and (
                    self.manager.aligned_points
                    or self.manager._span_plans.get(key) == signature
                )
                and kwargs["suffix_is_text_only"](n)
            )

        # SPEC-130: the descending re-probe compared the prompt with every entry of the salt again for
        # every refusal (measured: 56 ms once, 3.0 s over 100 refusals on a 200K prompt). The pass is
        # taken at the first refusal — a request that is not refused never pays for one.
        probe = None
        while maximum > 0:
            # Decide on the candidate before restoring it: a restore copies the whole KV.
            with hit_stages.stage("probe"):
                probed = self.manager.probe_exact_length(
                    token_ids, extra_hash, maximum, minimum, snapshot=probe
                )
            if probed:
                with hit_stages.stage(
                    "key"
                ):  # the candidate's own hash, over a view of the prompt
                    pkey = _sequence_hash(
                        whole[:probed]
                        if whole is not None
                        else tuple(token_ids[:probed]),
                        extra_hash,
                        self.manager.block_size,
                    )
                with hit_stages.stage("refuse"):
                    okay = acceptable(probed, pkey)
                if not okay:
                    maximum = probed - 1
                    if probe is None:
                        with hit_stages.stage("probe"):
                            probe = self.manager.probe_exact_snapshot(
                                token_ids, extra_hash, maximum
                            )
                    continue
            with hit_stages.stage("exact"):
                cache, n = self.manager.lookup_exact_cache(
                    token_ids,
                    extra_hash=extra_hash,
                    max_prefix_tokens=maximum,
                    min_prefix_tokens=minimum,
                    refresh_retention=False,
                    # The candidate boundary reaches the adoption (lead 04:4x): a RAM-resident
                    # entry at exactly `probed` with capacity for the prompt is ALIASED in place
                    # instead of cloned. A refusal after the adoption is undone by retract_lookup
                    # (the undo record carries the retired entry — it must never be lost).
                    adopt_at=probed,
                )
            if cache is None or not n:
                return None
            with hit_stages.stage("key"):
                key = _sequence_hash(
                    whole[:n] if whole is not None else tuple(token_ids[:n]),
                    extra_hash,
                    self.manager.block_size,
                )
            with hit_stages.stage("refuse"):
                okay = acceptable(n, key)
            if okay:
                with hit_stages.stage("touch"):
                    self.manager.touch_boundary(token_ids[:n], extra_hash)
                return {
                    "matched_blocks": [],
                    "warm_cache": cache,
                    "prefix_len": n,
                    "extra_hash": extra_hash,
                    "full_input_ids": list(token_ids),
                }
            # Refused after the restore: it served nothing, so it is not a hit.
            with hit_stages.stage("refuse"):
                self.manager.retract_lookup(n)
            maximum = n - 1
        return None

    def _note_own_place(self, key) -> None:
        """A checkpoint of the server's own that a request with cache marks may restore although it is none of its marks."""
        tails = self.manager.__dict__.setdefault("_tail_keys", {})
        tails[key] = True
        while len(tails) > 1024:
            tails.pop(next(iter(tails)))

    def _publish_checkpoint_policy(self, tokens, extra_hash, policy, signature):
        if policy is None:
            return
        duration = next(
            (
                ttl
                for n, ttl in policy.get("writes", policy["points"])
                if n == len(tokens)
            ),
            None,
        )
        if duration is None and len(tokens) in policy.get("own", ()):
            # the server's own places (fork points, where the prompt parts from another) are no marks of the client: no
            # TTL, but a later prompt that starts with them may resume there
            key = _sequence_hash(tokens, extra_hash, self.manager.block_size)
            self._note_own_place(key)
            if len(tokens) == policy.get("part_at"):
                self.manager._part_keys = {
                    **dict(
                        list(self.manager.__dict__.get("_part_keys", {}).items())[-255:]
                    ),
                    key: True,
                }
            return
        if duration is None:
            # an interior fork point rides along with the policy's lengths but is not one of its breakpoints: it has no
            # client TTL to protect and is not the prompt-end tail (StopIteration here failed every such store, 12-12 04:53)
            return
        self.manager.protect_boundary(tokens, extra_hash, duration)
        key = _sequence_hash(tokens, extra_hash, self.manager.block_size)
        self.manager._span_plans[key] = signature
        while len(self.manager._span_plans) > _BORN_MAX:
            self.manager._span_plans.pop(next(iter(self.manager._span_plans)))
        if policy.get("tail") == len(tokens):
            # The server's own prompt-end checkpoint: the next turn of this conversation may resume
            # from it although it is not one of that turn's declared breakpoints.
            self._note_own_place(key)
        policy["written"] = max(policy.get("written", 0), len(tokens))

    # Set around a runner generator step and by the round driver for a lone row (it flushes at its own
    # step boundary); other APC callers keep synchronous admission.
    defer_checkpoint_stores = False

    def store_decode_tail(
        self, token_ids, prompt_cache, *, extra_hash=0, owned=False
    ) -> bool:
        """Store a finished reply's cache (prompt + the reply tokens it holds) at its own length,
        off the prefill grid, and remember that length for the follow-up's lookup
        (YUNSHU_NEXT_TURN_PREFILL=decode, user 2026-11-02). ``owned``: ``prompt_cache`` is a private
        copy (the decode batch's cut-out) the checkpoint keeps as it is; retained anchors then view
        it, as they view a stored copy."""
        self.manager.last_store_refusal = None
        if not self.enabled:
            return False
        from mlx_vlm.apc import snapshot_prompt_cache_row

        snapshot = snapshot_prompt_cache_row(prompt_cache, 0, clone=False)
        if snapshot is None:
            return False
        tokens = tuple(map(int, token_ids))
        if not self.manager.store_exact_cache(
            tokens, snapshot, extra_hash=extra_hash, _any_length=True, _owned=owned
        ):
            return False
        if owned:
            self.manager.share_anchor_rows(tokens, extra_hash)
        self._note_decode_tail(tokens, extra_hash)
        return True

    def _note_decode_tail(self, tokens: tuple, extra_hash) -> None:
        """Remember a stored reply cache as (length, last token, digest of its tokens): the next lookup restores it only for a prompt
        that really starts with those tokens. A bare length slices whatever longer entry holds the prompt's own prefix, at a cut
        that is not on the cold prefill's chunk grid (the partial hit then differs from the cold run)."""
        n = len(tokens)
        key = _sequence_hash(tokens, int(extra_hash), self.manager.block_size)
        tails = self.manager.__dict__.setdefault("_decode_tail_lengths", {})
        lengths = tails.setdefault(int(extra_hash), [])
        entry = (n, int(tokens[-1]), key)
        if entry not in lengths:
            lengths.append(entry)
            del lengths[:-64]

    def republish_restore_point(self, token_ids, prompt_cache, *, extra_hash=0) -> bool:
        """Store, without a copy, the state a request resumed from: ``prompt_cache`` holds the
        row's own prefill buffers once the decode batch has copied them (rows past the restore
        point zeroed) and the recurrent state captured at the restore. A follow-up that resumed
        a standing reply cache leaves no checkpoint of it in the table, so a retry of that
        follow-up (the same prompt again) would re-prefill from the last grid checkpoint
        (2.95 s at 33K); this one serves it bit for bit. An ordinary evictable entry, owned:
        its bytes are counted once, as the buffers' only holder."""
        if not self.enabled:
            return False
        tokens = tuple(map(int, token_ids))
        if not self.manager.store_exact_cache(
            tokens, prompt_cache, extra_hash=extra_hash, _owned=True, _any_length=True
        ):
            return False
        self._note_decode_tail(tokens, extra_hash)
        # what the last request restored: the supersede of its own reply keeps it for a retry
        self.manager._last_hit = (tokens, int(extra_hash))
        return True

    def offer_standing(self, token_ids, rows, *, extra_hash=0) -> None:
        """The last reply's live cache (a single-row snapshot viewing its buffers), handed
        to the next lookup that extends it: TensorFold's standing slot (qwen27_resume.zig),
        the follow-up resumes in place with no store copy and no restore copy.

        Held on the shared manager, not on this coordinator: each generator binds its own
        coordinator, so the follow-up's lookup runs on another one (a standing cache kept here
        was never found: 8K turn 2 took the 8192 checkpoint, 2026-11-02)."""
        self.manager._standing = (tuple(map(int, token_ids)), rows, int(extra_hash))
        from .kernels.buffer_cache import hold_standing

        hold_standing(
            self.manager, "_standing"
        )  # the idle trim releases it with the pool

    def take_standing(self):
        return self.manager.__dict__.pop("_standing", None)

    def _lookup_decode_tail(self, token_ids, **kwargs):
        """The longest stored reply cache that is a prefix of this prompt, or None."""
        extra_hash = int(kwargs.get("extra_hash", 0) or 0)
        standing = self._standing_for_this_row()
        if standing is not None:
            tokens, rows, salt = standing
            n = len(tokens)
            with hit_stages.stage("reach"):
                same, reach = self._standing_reach(token_ids, **kwargs)
            if reach == n:
                self.manager._standing = None
                with self.manager.lock:
                    self.manager.stats.hits += 1
                    self.manager.stats.matched_tokens += n
                self.manager._hit_undo.append(
                    {
                        "n": n,
                        "deltas": {"hits": 1, "matched_tokens": n},
                        "ekey": None,
                        "eprior": None,
                        "standing": True,
                    }
                )
                # what this request restored (the bits of the idle store's copy, when there is
                # one): the supersede of its own reply keeps that checkpoint for a retry
                self.manager._last_hit = (tokens, int(extra_hash))
                logger.info(
                    "APC: resumed the standing reply cache in place (%d tokens)", n
                )
                return {
                    "matched_blocks": [],
                    "warm_cache": rows,
                    "prefix_len": n,
                    "extra_hash": extra_hash,
                    "full_input_ids": list(token_ids),
                    "standing": True,
                }
            # why the follow-up did not extend the standing reply: a cache miss must name its
            # cause (another conversation, a different salt, or a re-rendered reply)
            logger.info(
                "APC: standing reply cache not resumed: salt %s, prompt diverges at %d of %d "
                "(held %r, prompt %r)",
                "same" if salt == extra_hash else "differs",
                same,
                n,
                list(tokens[same : same + 4]),
                list(token_ids[same : same + 4]),
            )
            if reach:
                self.manager._standing = None
                for c in rows:
                    c.offset = same
                with self.manager.lock:
                    self.manager.stats.hits += 1
                    self.manager.stats.matched_tokens += same
                self.manager._last_hit = (tokens[:same], int(extra_hash))
                logger.info(
                    "APC: resumed the standing reply cache in place cut to %d of %d tokens",
                    same,
                    n,
                )
                return {
                    "matched_blocks": [],
                    "warm_cache": rows,
                    "prefix_len": same,
                    "extra_hash": extra_hash,
                    "full_input_ids": list(token_ids),
                    "standing": True,
                }
            # Another prompt came first: the buffers go to the restore pool, where a finished
            # reply's buffers went before they were held standing (same memory, and this
            # request's restore writes into them instead of allocating).
            self.manager._standing = None
            from .kernels.buffer_cache import offer_restore_buffers

            offer_restore_buffers(rows)
        for n in self._stored_replies(token_ids, **kwargs):
            cache, got = self.manager.lookup_exact_cache(
                token_ids,
                extra_hash=extra_hash,
                max_prefix_tokens=n,
                # the upstream bound is exclusive (the policy path passes n - 1 too)
                min_prefix_tokens=n - 1,
                refresh_retention=False,
            )
            if cache is not None and got == n:
                return {
                    "matched_blocks": [],
                    "warm_cache": cache,
                    "prefix_len": n,
                    "extra_hash": extra_hash,
                    "full_input_ids": list(token_ids),
                }
            if cache is not None:
                self.manager.retract_lookup(got)
        return None

    def _lookup_canonical(self, token_ids, **kwargs):
        stride = getattr(self.manager, "prefill_stride", 0)
        # Media processors may expand / reshape positions; retain their existing
        # boundary policy. Text prefixes use the same grid in cold and warm runs.
        if not stride or kwargs["prefix_has_media"](len(token_ids)):
            context = _MEDIA_COST.set(self.media_checkpoint)
            try:
                return super().lookup(token_ids, **kwargs)
            finally:
                _MEDIA_COST.reset(context)
        policy = (
            id(self.manager),
            stride,
            self.manager.align_prefill_boundary(
                len(token_ids) - self.manager.exact_cache_guard_tokens
            ),
            self.manager.head_boundary(token_ids),
            frozenset(self.manager.semantic_boundaries(token_ids)),
            self.manager.tail_cut(token_ids),
        )
        context = _CANONICAL_LOOKUP.set(policy)
        try:
            return super().lookup(token_ids, **kwargs)
        finally:
            _CANONICAL_LOOKUP.reset(context)

    def merge_rows(self, picks, prefix_lens, *, kv_quant_config=None):
        """Keep the reserved capacity of a private, single-row native restore."""
        from mlx_vlm.apc_adapters import merge_cache_entries
        from mlx_vlm.models.cache import ArraysCache, BatchKVCache, KVCache

        hit = picks[0] if len(picks) == 1 else None
        rows = hit.get("warm_cache") if hit is not None else None
        prefix = int(prefix_lens[0]) if len(prefix_lens) == 1 else 0
        if (
            self.enabled
            and self.is_checkpoint
            and kv_quant_config is None
            and prefix > 0
            and rows
            and all(
                type(c) is ArraysCache
                or (
                    type(c) is KVCache
                    and c.offset == prefix
                    and c.keys is not None
                    and c.values is not None
                    and c.keys.shape[0] == 1
                )
                for c in rows
            )
        ):
            import mlx.core as mx

            lengths = self.manager.memory_plan.lengths
            # The measured suffix-prefill win does not extend to one-token
            # revisits. Keep their upstream merge; unknown plans do likewise.
            arrays_view = len(lengths) == 1 and lengths[0] - prefix >= 64
            merged = []
            for c in rows:
                if type(c) is KVCache:
                    batch = BatchKVCache([0])
                    # New array handles share the already-detached restore's
                    # buffers. MLX copy-on-write protects any retained source
                    # handles; no physical row copy or capacity truncation.
                    batch.keys = c.keys.view(c.keys.dtype)
                    batch.values = c.values.view(c.values.dtype)
                    batch._idx = prefix
                    batch.offset += prefix
                    merged.append(batch)
                else:
                    row = single_native_arrays_row(c) if arrays_view else None
                    merged.append(
                        row if row is not None else merge_cache_entries([c], [prefix])
                    )
            if all(c is not None for c in merged):
                mx.eval([c.state for c in merged])
                with self.manager.lock:
                    self.manager.stats.restored_tokens += prefix
                return merged, prefix
        return super().merge_rows(picks, prefix_lens, kv_quant_config=kv_quant_config)

    def _remember_checkpoint(self, token_ids, extra_hash):
        key = _sequence_hash(token_ids, int(extra_hash), self.manager.block_size)
        self.__dict__.setdefault("_quarantine_keys", set()).add(key)

    def quarantine(self):
        self.discard_deferred_checkpoints()
        self.manager.invalidate_exact(self.__dict__.pop("_quarantine_keys", set()))

    def store_checkpoint(
        self, token_ids, prompt_cache, *, extra_hash=0, batch_idx=None, alias_leading=0
    ) -> bool:
        self._remember_checkpoint(token_ids, extra_hash)
        # alias_leading: the number of LEADING prompt_cache components whose K/V may be aliased
        # instead of copied (the row's own caches). The MTP head caches the driver appends after
        # them are trimmed during decode and stay on the copying path (see _alias_or_clone).
        if hasattr(self.manager, "observation"):
            self.manager.observation.request_id = self.manager.__dict__.get(
                "_console_generations", {}
            ).get(getattr(self, "_request_generation", None))
        tokens = None
        if getattr(self, "_current_ids", None) is None:
            tokens = tuple(
                token_ids
            )  # no plan was begun: the stored ids are the request key
        if self.store_declines(len(token_ids), tokens):
            return False
        if tokens is None:
            tokens = tuple(token_ids)
        full_ids = getattr(self, "_current_ids", tokens)
        _, policy = self._request_state(full_ids)
        signature = ()
        if policy is not None:
            points = self.checkpoint_lengths(full_ids, set(), begin=False)
            signature = tuple(p for p in points if p < len(tokens) and p % 2048)
        from mlx_vlm.apc import _cache_nbytes
        from mlx_vlm.models.cache import (
            ArraysCache,
            BatchKVCache,
            BatchRotatingKVCache,
            KVCache,
            RotatingKVCache,
        )

        # Multi-row extraction and custom contracts stay on the upstream path.
        # Native single-row caches (including the spec lane's BatchKVCache) only
        # build lazy, detached arrays and copy Python metadata in these adapters.
        from .blocks.owned import base_class

        can_defer = (
            self.defer_checkpoint_stores
            and self.enabled
            and self.is_checkpoint
            and batch_idx in (None, 0)
            and bool(prompt_cache)
            and all(
                base_class(type(c))
                in (ArraysCache, KVCache, RotatingKVCache, *_extra_defer_types())
                or (
                    type(c) in (BatchKVCache, BatchRotatingKVCache)
                    and c.is_single_row()
                )
                for c in prompt_cache
            )
        )
        size = _cache_nbytes(prompt_cache) if can_defer else 0
        if can_defer and self.manager.is_fork_point(tokens):
            # the flush stores a fork point as views of the tip's rows: it adds only its recurrent state, and counting its
            # K/V pushed the tip's capture over the budget into an immediate full-copy store (27B 120K: +15 GiB resident)
            state = self.manager._state_bytes
            size = min(size, FORK_STATE_ASSUMED if state is None else state)
        pending_bytes = getattr(self, "_deferred_bytes", 0)
        if not can_defer:
            # Multi-row extraction and custom contracts stay on the upstream immediate path
            # (see can_defer above): they cannot build a lazy snapshot, so they keep the
            # synchronous store.
            ok = self._store_unfenced(
                token_ids, prompt_cache, extra_hash=extra_hash, batch_idx=batch_idx
            )
            if ok:
                self._publish_checkpoint_policy(tokens, extra_hash, policy, signature)
                # an immediate store superseded the earlier checkpoints without a flush to
                # follow: anchors would otherwise keep (and pin) their own buffers
                share = getattr(self.manager, "share_anchor_rows", None)
                if share is not None:
                    share(tokens, extra_hash)
            return ok
        # SPEC-65c Q2 (lead 12-20 16:3x): a capturable store ALWAYS defers, over the RAM tier
        # or not -- it is never written inline on the driver thread. The old budget gate
        # (resident + pending + size > memory_max_bytes -> _store_unfenced) sent over-budget
        # interval captures to upstream's synchronous serialization: before10 measured it -- a
        # 249856-token checkpoint (6280 MiB over a 2 GiB tier) held the driver thread 3386 ms
        # ("deferred=True, other rows 1") and silenced the streaming row 4429.6 ms. The lazy
        # snapshot pins only the row's own live buffers (the leading K/V is aliased: immutable
        # MLX arrays, append-only caches, never trimmed during decode; the trimmed MTP caches
        # stay on the copying path), so deferring retains nothing the row's own lifetime does not
        # already retain -- and the in-budget defer path has always flushed live-row captures
        # through the owned write-behind handoff (the reference path's route since 12-11). The
        # per-row flush (SPEC-65b Q2) publishes after the row's first token; a cancelled row
        # flushes and discards. The deferred footprint stays tracked in _deferred_bytes below:
        # the tier budget no longer refuses it, and the handoff's outstanding-bytes accounting
        # (make-room subtracts it) is the pressure valve.
        targets: list[Any] = []
        snapshot = [
            _alias_or_clone(
                c,
                min_capacity_tokens=None,
                eval_targets=targets,
                alias=i < alias_leading,
            )
            for i, c in enumerate(prompt_cache)
        ]
        if all(c is not None for c in snapshot) and self.manager.is_fork_point(tokens):
            _stub_fork_rows(snapshot, targets)
        if any(c is None for c in snapshot):
            ok = self._store_unfenced(
                token_ids, prompt_cache, extra_hash=extra_hash, batch_idx=batch_idx
            )
            if ok:
                self._publish_checkpoint_policy(tokens, extra_hash, policy, signature)
                # an immediate store superseded the earlier checkpoints without a flush to
                # follow: anchors would otherwise keep (and pin) their own buffers
                share = getattr(self.manager, "share_anchor_rows", None)
                if share is not None:
                    share(tokens, extra_hash)
            return ok
        pending = self.__dict__.setdefault("_deferred_checkpoints", [])
        pending.append(
            (
                tuple(token_ids),
                snapshot,
                int(extra_hash),
                targets,
                getattr(
                    self,
                    "_request_generation",
                    getattr(self.manager, "_generation", None),
                ),
                policy,
                signature,
            )
        )
        self._deferred_bytes = pending_bytes + size
        self.deferred_checkpoint_count = (
            getattr(self, "deferred_checkpoint_count", 0) + 1
        )
        # "stored" means captured here: the runner guarantees a flush after its
        # first emitted token. A cancelled prefill explicitly discards its captures.
        return True

    def _store_unfenced(
        self, token_ids, prompt_cache, *, extra_hash, batch_idx
    ) -> bool:
        """Upstream's immediate checkpoint store without its writer-queue join.

        ``APCCoordinator.store_checkpoint`` calls ``disk.flush()`` before it extracts a batch-shaped row, which joins every
        queued SSD file write on the MLX thread: production 12-11 stalled the first token of 100K-170K turns 3-13 s there
        (``ckpt`` stage, stall stacks ``_store_inline`` -> ``store_checkpoint`` -> ``flush``) while 100-800 MB checkpoint files
        were being written. The flush is skipped like ``store_exact_cache`` skips it (the write queue is bounded); only a store
        that memory refused because the writer still holds tensors joins the queue and retries."""
        manager = self.manager
        skips = manager.stats.memory_skips
        token = _ADMISSION.set(True)
        try:
            ok = bool(
                super().store_checkpoint(
                    token_ids, prompt_cache, extra_hash=extra_hash, batch_idx=batch_idx
                )
            )
        finally:
            _ADMISSION.reset(token)
        if ok or manager.stats.memory_skips == skips:
            return ok
        return bool(
            super().store_checkpoint(
                token_ids, prompt_cache, extra_hash=extra_hash, batch_idx=batch_idx
            )
        )

    def defer_reference_checkpoint(self, token_ids, entries, *, extra_hash=0) -> bool:
        """Queue a checkpoint whose ``entries`` are the row's own buffers (a move: nothing to copy, nothing to evaluate), for
        ``flush_deferred_checkpoints`` to store as an owned snapshot. The caller guarantees the buffers are held by nobody else
        (the decode batch has copied the row's prefill caches and dropped them) and that the entries are valid at
        ``len(token_ids)`` tokens (``apc_reference``)."""
        if not self.enabled or not entries:
            return False
        tokens = tuple(token_ids)
        if self.store_declines(len(tokens), tokens):
            return False
        full_ids = getattr(self, "_current_ids", tokens)
        _, policy = self._request_state(full_ids)
        signature = ()
        if policy is not None:
            points = self.checkpoint_lengths(full_ids, set(), begin=False)
            signature = tuple(p for p in points if p < len(tokens) and p % 2048)
        self.__dict__.setdefault("_reference_keys", set()).add(
            (tokens, int(extra_hash))
        )
        self._remember_checkpoint(tokens, extra_hash)
        pending = self.__dict__.setdefault("_deferred_checkpoints", [])
        pending.append(
            (
                tokens,
                list(entries),
                int(extra_hash),
                [],
                getattr(
                    self,
                    "_request_generation",
                    getattr(self.manager, "_generation", None),
                ),
                policy,
                signature,
            )
        )
        self.deferred_checkpoint_count = (
            getattr(self, "deferred_checkpoint_count", 0) + 1
        )
        _engagement.count("apc_reference_checkpoint")
        return True

    def flush_deferred_checkpoints(self) -> None:
        pending = self.__dict__.pop("_deferred_checkpoints", [])
        self._deferred_bytes = 0
        if not pending:
            return
        # The copies below are lazy until evaluated, so each still pins the live
        # cache's buffers as they were at capture. Free what these checkpoints supersede
        # first (the same drops ``store_exact_cache`` makes), then copy a few arrays at a
        # time across all checkpoints so the pinned buffers go as the copies appear.
        # Same operations and bits as evaluating everything at once; only the peak differs.
        failure: Exception | None = None
        try:
            t0 = time.perf_counter()
            release = getattr(self.manager, "release_superseded", None)
            kept_out = getattr(self.manager, "kept_out", None)
            if kept_out is not None:
                fork = self.manager.is_fork_point
                pending = [p for p in pending if fork(p[0]) or not kept_out(p[1])]
                if not pending:
                    return
            for tokens, _, extra_hash, _, generation, _, _ in pending:
                if release is not None:
                    release(tokens, extra_hash, _generation=generation)
            t_release = time.perf_counter()
            shared: list = []
            views = share_prefix_rows(
                pending,
                unbounded=self.manager.is_fork_point,
                shared_out=shared,
                stored_donor=getattr(self.manager, "stored_donor", None),
            )
            t_share = time.perf_counter()
            # a fork point with no donor (its tip was neither in this batch nor stored) holds no rows: it is not stored
            pending = [p for p in pending if not _fork_unresolved(p[1])]
            if not pending:
                return
            longest = max(pending, key=lambda p: len(p[0]))
            share_lazy = getattr(self.manager, "share_anchor_rows_lazy", None)
            if share_lazy is not None:
                # retained anchors give up their own rows before the new copy is made
                views = views + share_lazy(longest[0], longest[1], longest[2])
            materialize([entry[3] for entry in pending])
            t_mat = time.perf_counter()
            if views:
                import mlx.core as mx

                mx.eval(views)
                proved = getattr(self.manager, "anchors_proved", None)
                if proved is not None:
                    proved()
            t_views = time.perf_counter()
            store_ms = []
            for (
                tokens,
                snapshot,
                extra_hash,
                _targets,
                generation,
                policy,
                signature,
            ) in pending:
                kwargs = {"extra_hash": extra_hash, "_owned": True}
                if generation is not None:
                    kwargs["_generation"] = generation
                t_store = time.perf_counter()
                reference = (tokens, int(extra_hash)) in self.__dict__.get(
                    "_reference_keys", ()
                )
                no_alloc = _NO_ALLOCATION.set(reference)
                try:
                    if self.manager.store_exact_cache(tokens, snapshot, **kwargs):
                        self._publish_checkpoint_policy(
                            tokens, extra_hash, policy, signature
                        )
                except Exception as exc:  # the rest still get their turn
                    logger.warning(
                        "APC flush: store of %d tokens failed: %s", len(tokens), exc
                    )
                    failure = failure or exc
                finally:
                    _NO_ALLOCATION.reset(no_alloc)
                store_ms.append(
                    f"{len(tokens)}t:{(time.perf_counter() - t_store) * 1e3:.1f}"
                )
            register = getattr(self.manager, "register_prefix_share", None)
            if register is not None:
                for record in shared:
                    register(*record)
        finally:
            finish = getattr(self.manager, "finish_anchor_sharing", None)
            if finish is not None:
                finish()
        logger.info(
            "APC flush: %d checkpoint(s) %s (arrays copied %s MiB, %d shared views): release %.1f"
            " share %.1f materialize %.1f views %.1f stores [%s] finish %.1f ms",
            len(pending),
            [len(p[0]) for p in pending],
            sum(int(t.nbytes) for p in pending for t in p[3]) >> 20,
            len(views),
            (t_release - t0) * 1e3,
            (t_share - t_release) * 1e3,
            (t_mat - t_share) * 1e3,
            (t_views - t_mat) * 1e3,
            ", ".join(store_ms),
            (time.perf_counter() - t_views) * 1e3
            - sum(float(x.split(":")[1]) for x in store_ms),
        )
        if failure is not None:
            raise failure

    def discard_deferred_checkpoints(self) -> None:
        self.__dict__.pop("_deferred_checkpoints", None)
        self._deferred_bytes = 0

    def _hit_len(self, token_ids) -> int:
        """Tokens the lookup of this request just restored (0: a miss, no lookup ran, or the slot
        holds a hit written under another salt). The slot is one manager-level "what the last
        request restored" that every coordinator reads; its sibling reads (the retry anchor, the
        shared-anchor donor) require the slot's extra_hash to equal the reading request's, and this
        coordinator's lookup recorded the salt it used (_lookup_extra) — the manager writes the
        slot with that same value. A tokens-only match let a conversation plan against another
        conversation's hit whenever the two shared prompt tokens (SPEC-22 item 3): the plan lost
        its off-grid tail checkpoint and the next turn re-prefilled from an older grid point."""
        last = self.manager.__dict__.get("_last_hit")
        own = self.__dict__.get("_lookup_extra")
        if (
            not last
            or not last[0]
            or own is None
            or last[1] != own
            or len(last[0]) >= len(token_ids)
        ):
            return 0
        return len(last[0]) if tuple(token_ids[: len(last[0])]) == tuple(last[0]) else 0

    def _parting(self, token_ids, final: int, marked: bool = False) -> int:
        """Where this prompt parts from a recent one, when a checkpoint may lie there; else 0.

        On a layer whose prefill is not split-invariant an extra cut is another computation than the cold one, so a plain
        prompt gets none. A prompt with cache marks (``marked``) is cut at every turn anyway: there any place on the grid will do.
        """
        mgr = self.manager
        if not (
            mgr.aligned_points
            if marked
            else mgr.prefill_alignment and mgr.divergence_cuts
        ):
            return 0
        n = mgr.divergence_point(token_ids, self.__dict__.get("keep_prompt", True))
        return n if mgr.exact_cache_min_tokens <= n < final else 0

    def checkpoint_lengths(
        self,
        token_ids,
        media_token_ids,
        *,
        begin=True,
        extra_hash=0,
        stable_prefix_len=0,
        cut=None,
    ):
        """``cut(n)`` moves a planned length to one the prompt allows (a content-keyed media prompt: in front of the image
        it would end in); it runs before any length is recorded as storable. The planning call's ``cut`` (``begin``) is
        kept for the later calls of the same row (the store paths recompute the plan)."""
        if begin:
            self._cut = cut
        cut = cut or self.__dict__.get("_cut") or (lambda n: n)
        # mlx-vlm supplies stable-prefix hints to its own checkpoint policy.
        # Yunshu owns its head/final/interval boundaries and semantic hash plan;
        # accepting the hints must not change the prefill spans or cache keys.
        if begin:
            if hasattr(self.manager, "observation"):
                pending_ids = self.manager._console_requests.get(tuple(token_ids))
                self.manager.observation.request_id = (
                    pending_ids.popleft() if pending_ids else None
                )
                if pending_ids is not None and not pending_ids:
                    self.manager._console_requests.pop(tuple(token_ids), None)
            self._current_ids = tuple(token_ids)
        final = cut(self.checkpoint_len(token_ids, media_token_ids))
        mgr = self.manager
        policy = self.request(token_ids)
        media_end = _media_end(token_ids, media_token_ids)
        has_media = media_end > 0
        tail = (
            0
            if policy
            else mgr.tail_cut(token_ids, self._hit_len(token_ids) if begin else 0)
        )
        tail = cut(tail) if tail else 0
        if tail and has_media:
            # the cut may not split a media span: the suffix after it must be text only (a prompt that ends inside its image has none)
            if _behind_media(tail, media_end, tail) != tail:
                tail = 0
        if final <= 0 and not tail:
            return []
        stride = getattr(mgr, "prefill_stride", 0)
        if has_media:
            stride = 0
        if policy:
            lengths = []
            dropped = 0
            for n, _ in policy["points"]:
                # A breakpoint off the prefill alignment, or one that cuts a media span / the final guard, cannot be a
                # checkpoint. Skip it instead of failing the whole lookup: one bad breakpoint in a long agent
                # conversation (an image in the history) used to turn every turn into a cold prefill (12-09: 360K
                # tokens, 140 s per turn).
                if mgr.aligned_points and not mgr.on_alignment(n):
                    dropped += 1
                    continue
                safe = _behind_media(n, media_end, final)
                if safe != n:
                    dropped += 1
                    continue
                n = cut(n)
                if n >= mgr.exact_cache_min_tokens:
                    lengths.append(n)
            if dropped:
                logger.info(
                    "APC: %d cache breakpoint(s) skipped (off the alignment or inside a media span)",
                    dropped,
                )
                if not lengths and final >= mgr.exact_cache_min_tokens:
                    lengths.append(
                        final
                    )  # keep the conversation cacheable at its own safe boundary
            if not has_media:
                # a served chat request carries a policy: its interior fork points ride along (a prompt edited below its tip restores one)
                forks = [n for n in map(cut, mgr.fork_points(final)) if n > 0]
                # and the place where it parts from a recent prompt: a question put behind a growing conversation parts
                # from the last one just in front of the question, far from any of its marks. A checkpoint like any other
                # (a fork point is kept only where there is room to spare). Asked once for a request: its answer depends
                # on what other prompts came in between.
                if "part" not in policy:
                    policy["part"] = self._parting(token_ids, final, marked=True)
                part = cut(policy["part"]) if policy["part"] else 0
                # ``points`` names every place a lookup may take, ``writes`` the few that are stored
                writes = {n for n, _ in policy.get("writes", policy["points"])}
                if (
                    part in forks or part in writes or not writes
                ):  # none: the client wants nothing stored
                    part = 0
                policy["part_at"] = part
                own = frozenset([*forks, part] if part else forks)
                if own:
                    policy["own"] = own
                    key = getattr(self, "_current_ids", None)
                    if key is None or len(key) != len(token_ids):
                        key = tuple(token_ids)
                    self._policy_forks = (key, own)
                if part:
                    lengths.append(part)
                if forks:
                    lengths.extend(forks)
                    mgr.register_fork_points(token_ids, forks)
            if begin:
                mgr.begin_request()
                self._request_generation = mgr._generation
                self._split_lengths = False
            return sorted(set(lengths))
        lengths = {final} if final > 0 else set()
        if tail:
            lengths.add(tail)
            mgr.register_tail_cut(token_ids, tail)
        interval = mgr.checkpoint_interval_tokens
        if interval > 0 and mgr.keep_interval_checkpoint:
            block = mgr.block_size
            interval = ((interval + block - 1) // block) * block
            last = ((final - 1) // interval) * interval
            if stride:
                last = (last // stride) * stride
            if mgr.aligned_points:
                last = self._aligned_media_safe(token_ids, last, media_token_ids)
            else:
                last = _behind_media(last, media_end, final)
            last = cut(last)
            if mgr.exact_cache_min_tokens <= last < final:
                lengths.add(last)
        if stride:
            turn = cut(mgr.last_turn_start(token_ids))
            if mgr.exact_cache_min_tokens <= turn < final:
                lengths.add(turn)
        head = cut(mgr.head_boundary(token_ids))
        if head:
            # media tokens (an image inside the system turn) must not be cut in half
            if _behind_media(head, media_end, final) != head:
                head = 0
        if head and mgr.exact_cache_min_tokens <= head < final:
            lengths.add(head)
            mgr.note_head(token_ids[:head])
        div = self._parting(token_ids, final)
        div = cut(div) if div else 0
        if div:
            if (
                mgr.exact_cache_min_tokens <= div < final
                and _behind_media(div, media_end, final) == div
            ):
                lengths.add(div)
        if not has_media:
            forks = [n for n in map(cut, mgr.fork_points(final)) if n > 0]
            if forks:
                lengths.update(forks)
                mgr.register_fork_points(token_ids, forks)
        if begin:
            mgr.begin_request()
        self._request_generation = mgr._generation
        self._store_lengths = frozenset(lengths)
        self._split_lengths = bool(stride)
        if stride:
            lengths.update(n for n in map(cut, range(stride, final, stride)) if n > 0)
            lengths.update(
                n for n in map(cut, mgr.semantic_boundaries(token_ids)) if 0 < n < final
            )
        return sorted(lengths)


def _media_end(token_ids, media_token_ids) -> int:
    """Where the last media span ends, 0 without media: one pass over the prompt for all the points that are asked about."""
    from mlx_vlm.apc import media_safe_prefix_min

    return int(media_safe_prefix_min(token_ids, media_token_ids))


def _behind_media(n: int, media_end: int, limit: int) -> int:
    """mlx-vlm's ``adjust_prefix_to_text_suffix_boundary`` with the end of the media known: ``n`` moved behind it, 0
    past ``limit``. Upstream reads the whole prompt at each call: a long conversation with a picture and hundreds of points
    held the MLX thread for 2.4 s (production, 2026-12-26)."""
    if limit <= 0 or n <= 0:
        return 0
    n = max(int(n), media_end)
    return n if n <= limit else 0


def _disk_tiers(disk) -> list[dict]:
    """Per-tier occupancy of the SSD store: a tiered store reports its own rows, the plain
    spill store is described from its counters."""
    snap = getattr(disk, "snapshot", None)
    if callable(snap):
        return list(snap())
    return [
        {
            "used_bytes": disk.disk_bytes,
            "cap_bytes": disk.max_bytes,
            "entries": len(disk._exact_index),
            "path": str(disk.dir.parent),
        }
    ]


def _disk_keys(disk) -> list:
    with disk._index_lock:
        keys = list(disk._exact_index)
    for tier in getattr(disk, "lower", ()):
        keys.extend(tier.index)
    return keys


def _plain_kv_rows(rows: Any) -> bool:
    """Every layer is a plain attention ``KVCache`` holding keys (no recurrent state to cut)."""
    from mlx_vlm.models.cache import KVCache

    return bool(rows) and all(
        type(c) is KVCache and c.keys is not None and c.values is not None for c in rows
    )


class YunshuAPCManager(APCManager):
    # reserve_policy(context_tokens, storing) -> bytes | None: the free room APC must leave under the working
    # set at ``reserve_context`` tokens, from the engine's measured numbers: for a store the next request of
    # the conversation (KV + expansion + prefill workspace), for a prefill-time check that request's own
    # workspace. None (or no policy) keeps the static reserve.
    reserve_policy: Any = None
    _prefill_reserve_bytes: int
    reserve_context: int = 0
    _storing: bool = False
    prefill_grid: Any = (
        None  # the atom grid of a layer that is not split-invariant (set at init)
    )
    # its part in the RAM budget the caches of all loaded models share (``apc/shared_budget.py``); None: on its own
    share: Any = None
    _own_max_bytes: int = 0
    _held = Held()
    # the checkpoints a person stored or read (the others are background work's)
    _persons: frozenset | set = frozenset()

    @property
    def memory_max_bytes(self) -> int:
        limit = (
            None
            if self.share is None
            else self.share.limit(background=_BACKGROUND.get())
        )
        own = self._own_max_bytes
        return own if limit is None else min(own, limit)

    @memory_max_bytes.setter
    def memory_max_bytes(self, value: int) -> None:
        self._own_max_bytes = int(value)

    def own_max_bytes(self) -> int:
        return self._own_max_bytes

    def held(self) -> Held:
        return self._held

    def count_held(self) -> None:
        with self.lock:
            self._held = self._count_locked()[0]

    def _count_locked(self) -> tuple[Held, list]:
        """What this cache holds, and its keys in the order they go: background work's first, then as eviction takes them."""
        from mlx_vlm.apc import _cache_nbytes

        table = self._exact_cache
        self._persons = {k for k in self._persons if k in table}
        guard = getattr(table, "protect", None) or (lambda key: False)
        keys = [k for k in table if not guard(k)]
        keys += sorted(
            (k for k in table if guard(k)), key=lambda k: len(table[k].token_ids)
        )
        keys.sort(key=lambda k: k in self._persons)
        own = [
            max(
                0,
                _cache_nbytes(table[k].prompt_cache) - self._kv_share.get(k, (0, 0))[1],
            )
            for k in keys
        ]
        n = len(keys) - len(self._persons)
        held = Held(self._resident_bytes_locked(), tuple(own[:n]), tuple(own[n:]))
        return held, keys

    def give(self, want: int, keep: int | None) -> int:
        """Drop whole checkpoints (``shared_budget.Cache``); they leave as in ``shed_ram``."""
        import mlx.core as mx

        table = self._exact_cache
        with self.lock:
            before, keys = self._count_locked()
            n, _ = before.goes(want, keep)
            if n and n == len(keys):
                self._newest_first()
            elif n:
                for key in reversed(keys[:n]):
                    table.move_to_end(key, last=False)
            try:
                for _ in range(n):
                    table.popitem(last=False)
                    self.stats.evictions += 1
                    self.stats.memory_evictions += 1
            finally:
                table.draining = False
            self._held = self._count_locked()[0]
            freed = before.nbytes - self._held.nbytes
        if n:
            mx.clear_cache()
        return freed

    def _note_shared(self, key: Any = None) -> None:
        """After a store, a hit (``key``: its checkpoint) or a shed: whose it is, and what this cache holds now."""
        if self.share is None:
            return
        if key is not None and not _BACKGROUND.get():
            self.share.note_use()
            with self.lock:
                if key in self._exact_cache:
                    self._persons = {*self._persons, key}
        if len(self.share.budget.shares()) > 1:
            self.count_held()

    def _shared_room(self, nbytes: int, required: int) -> bool:
        """Before a checkpoint of ``nbytes`` is kept: whether the budget has room for it, taken from the other models' caches
        where they leave it. ``required``: the free memory it needs besides. Background work gets room from its own kind only."""
        if self.share is None:
            return True
        background = _BACKGROUND.get()
        limit, resident = self.memory_max_bytes, self.resident_bytes()
        if background and self.share.in_use():
            short = max(resident + nbytes - limit, required - self._memory_headroom())
            if short > 0:
                with self.lock:
                    held = self._count_locked()[0]
                if held.goes(None, None)[1] < short:
                    return False
                self.give(short, None)
                resident = self.resident_bytes()
        self.share.claim(
            min(resident + nbytes, limit),
            background=background,
            worth=lambda given: self._memory_headroom() + resident + given >= required,
        )
        return True

    def kept_out(self, prompt_cache: Any) -> bool:
        """Whether a checkpoint will be neither in RAM, whatever may go for it, nor on the SSD: then the earlier one of its
        conversation stays, which it would replace."""
        from mlx_vlm.apc import _cache_nbytes

        size = int(_cache_nbytes(prompt_cache))
        if self.share is None or not self._tier_unreliable(size):
            return False
        # its own ceiling, not what the caches of the other models leave of it
        if size > self._own_max_bytes:
            self._raise_ram_ceiling(size)
        left = self.memory_max_bytes
        if _BACKGROUND.get() and self.share.in_use():
            with self.lock:
                left -= sum(self._count_locked()[0].persons)
        if size <= left:
            # the room _make_room asks for, if all this cache holds went
            storing, self._storing = self._storing, True
            try:
                required = self.memory_reserve_bytes + self._prefill_reserve_bytes
            finally:
                self._storing = storing
            left = self._memory_headroom() + self.resident_bytes() - required
            if left >= 0:
                return False
        logger.warning(
            "APC: a checkpoint of %.2f GiB is not kept, %.2f GiB of RAM are left to it and there is no SSD cache for it; the"
            " earlier one of its conversation stays",
            size / GIB,
            max(0, left) / GIB,
        )
        return True

    @property
    def memory_reserve_bytes(self) -> int:
        static = int(getattr(self, "_static_reserve", 0))
        policy = self.reserve_policy
        if policy is None or self.reserve_context <= 0:
            return static
        if _DISK_RESTORE.get() is not None and not self._storing:
            # inside an SSD restore the prompt's input embeddings are not part of what the cache must leave free: the
            # restore replaces the prefill of everything it loads, and the batch runner's admission already holds the
            # whole prompt's estimate for this request. Production 12-12 10:15: a 906K-token turn's restore needed 2.8 GiB
            # with 18.7 free and was refused for a 16.5 GiB reserve, about 3.5 GiB of it the inputs of 906K tokens; the
            # turn prefilled cold.
            derived = policy(self.reserve_context, False, uncached_tokens=0)
        else:
            derived = policy(self.reserve_context, self._storing)
        return static if derived is None else int(derived)

    @memory_reserve_bytes.setter
    def memory_reserve_bytes(self, value: int) -> None:
        self._static_reserve = int(value)

    def __init__(
        self,
        *args: Any,
        head_marker: tuple[int, int] | None = None,
        keep_interval_checkpoint: bool = True,
        max_entries: int = MAX_ENTRIES,
        warm_mode: str = "off",
        warm_bytes: int = 0,
        prefill_stride: int = 0,
        prefill_alignment: int = 0,
        prefill_grid: Any = None,
        prefill_boundary_tokens: tuple[int, ...] = (),
        prefill_assistant_header: tuple[int, int] | None = None,
        prefill_message_end: int | None = None,
        prefill_turn_boundary: bool = False,
        persist_on_store: bool = False,
        persist_min_gain: int = 0,
        **kwargs: Any,
    ):
        overrides = dict(kwargs.pop("overrides", None) or {})
        overrides.setdefault("checkpoint_entries", max_entries)
        super().__init__(*args, overrides=overrides, **kwargs)
        # (<|im_start|>, user) token ids: the end of the system turn is the head boundary.
        self.head_marker = head_marker
        self.keep_interval_checkpoint = keep_interval_checkpoint
        self.prefill_stride = int(prefill_stride)
        self.prefill_alignment = int(prefill_alignment)
        # A layer that is not split-invariant takes checkpoints only on its prefill atom grid (``blocks.span.AtomGrid``), so a
        # hit restarts where a cold prefill also starts an atom (hit == cold); no turn-start / divergence cuts there.
        self.prefill_grid = None if self.prefill_alignment else prefill_grid
        # A divergence cut follows the recent prompts: a plan that must not depend on history turns it off.
        self.divergence_cuts = True
        if self.prefill_alignment not in (0, 64):
            raise ValueError("prefill alignment must be 0 or 64")
        self.prefill_boundary_tokens = frozenset(prefill_boundary_tokens)
        self.prefill_assistant_header = prefill_assistant_header
        # A turn-start cut splits a cold prefill there: only a family whose prefill is split-invariant (64-aligned
        # checkpoints, i.e. SPLIT_INVARIANT_PREFILL engaged) may take it without changing its outputs.
        self.turn_start_cuts = (
            self.aligned_points
        )  # on the atom grid a turn-start point costs no extra cut
        self.prefill_message_end = prefill_message_end
        # next-turn rehearsal: the end of every earlier assistant turn (the position of the
        # next turn's header) is a forward boundary and a restore point
        self.prefill_turn_boundary = bool(prefill_turn_boundary)
        from .cache_observation import Observation

        self.observation = Observation()
        self._console_requests: collections.OrderedDict[tuple, collections.deque] = (
            collections.OrderedDict()
        )
        self.lookups: collections.deque[Lookup] = collections.deque(maxlen=64)
        # What each recent hit added to the counters, so a refused restore can take it back.
        self._hit_undo: collections.deque[dict] = collections.deque(maxlen=64)
        from .apc_restore_cost import MediaRestoreCost

        self.media_restore_cost = MediaRestoreCost()
        self._generation = 0
        # Explicit endpoints are protected against superseding until their
        # inactivity TTL expires, always within the existing byte/entry budgets.
        self._retention: dict[int, tuple[float, int]] = {}
        self._span_plans: dict[int, tuple[int, ...]] = {}
        self._born: dict[int, int] = {}
        self._head_keys: set[int] = set()
        self._last_hit: tuple[tuple, int] | None = None
        self._state_bytes: int | None = (
            None  # recurrent-state bytes of one checkpoint, learned from a stored tip (None: not measured yet)
        )
        self._retry_anchor: int | None = (
            None  # key of the prompt-end checkpoint a reply cache superseded (spared by the anchor byte budget)
        )
        self._last_shared_keys: list[int] = []
        # entries whose rows are views of a buffer that is not known to be written (``_share_anchor_rows``)
        self._unproved: set[int] = set()
        self._nbytes_memo: dict[int, tuple[weakref.ReferenceType[Any], int]] = {}
        self._anchors: dict[int, int] = {}  # retained superseded checkpoint -> length
        # anchor -> (last token, middle token) of its prefix: _supersede compares these with the
        # new request before hashing the whole prefix, so an unrelated anchor costs two index ops
        self._anchor_sig: dict[int, tuple[int, int]] = {}
        # token ids of the latest next-turn rehearsal (engine._rehearse); its checkpoints
        # (RAM, and the SSD writes that finish later) are added without superseding the
        # previous request's
        self.keep_prior_for: tuple[int, ...] | None = None
        # entry key -> (root buffer owner key, K/V bytes it views instead of owning), and the
        # K/V bytes of each root buffer: lets resident_bytes count a shared buffer once.
        self._kv_share: dict[int, tuple[int, int]] = {}
        self._roots: dict[int, int] = {}
        self._head_prefixes: set[tuple[int, int]] = set()
        self._plock = threading.Lock()
        self.warm = None
        self._promoted: tuple[int, float] | None = None
        self.tier_hits: collections.Counter = collections.Counter()
        # Accounting only: prefix-boundary key -> [hits, last_hit monotonic]. Bounded; the
        # cache browser reads it. Never consulted by a lookup, so it cannot change a hit.
        self._entry_hits: collections.OrderedDict[int, list] = collections.OrderedDict()
        self.disk_superseded = 0
        # Evicted entries dropped instead of persisted (handoff-bound overflow, decision
        # 2026-12-10): exposed in snapshot() so a regression in handoff pressure is visible.
        self.dropped_unpersisted = 0  # evicted and not written: ``covered`` + ``lost``
        self.dropped_covered = 0
        self.dropped_lost = 0
        # write-behind: a stored checkpoint is queued to the SSD writer thread right away (see
        # ``_persist_behind``), so a kill or power loss costs at most the requests in flight
        self.persist_on_store = bool(persist_on_store)
        # Small gains wait in RAM; ordinary eviction uses the same bound. A full
        # maintenance drain and close() still write every RAM-only checkpoint.
        self.persist_min_gain = max(0, int(persist_min_gain))
        self.persist_deferred = 0
        self.persist_avoided_estimate_bytes = 0
        self._unpersisted: dict[int, None] = {}
        self._persist_lock = threading.RLock()
        self._drain_again = False
        self.persist_queued = 0
        if warm_mode != "off" and warm_bytes > 0:
            from .apc_warm import WarmTier

            try:
                self.warm = WarmTier(warm_mode, warm_bytes)
            except ImportError as e:
                logger.warning(
                    "APC WARM tier '%s' needs the 'compression' extra (%s); WARM off",
                    warm_mode,
                    e,
                )
        from .cache_observation import ObservedCache

        self._exact_cache = ObservedCache(
            self.observation,
            self._demote
            if isinstance(self.disk, SpillDiskStore) or self.warm is not None
            else None,
            protect=self._is_fresh_tip,  # SPEC-66: newest checkpoint evicted last
        )
        self._exact_cache.over_count = lambda: (
            len(self._exact_cache) > self._exact_cache_max
        )
        if isinstance(self.disk, SpillDiskStore):
            self.disk.on_exact_written = self._disk_superseded_by
            self.disk.on_writer_idle = lambda: self._drain_unpersisted(blocking=False)
            self.disk.observation = self.observation
            if self.persist_on_store:
                self.disk.write_due = self._oversized_write_due
            self.disk.event_origin = lambda key: self.__dict__.get(
                "_console_generations", {}
            ).get(
                # SPEC-66: a restore no longer re-births into _born; the restore record keeps
                # linking a restored checkpoint's disk events to the request that restored it.
                self._born.get(key)
                if key in self._born
                else self.__dict__.get("_restore_births", {}).get(key)
            )
            self._load_span_plans()

    # ── demotion: HOT -> WARM -> SSD ───────────────────────────────────
    def coming_bytes(self) -> int:
        """Evicted bytes the SSD writer still holds (``shed_ram`` counts them as freed)."""
        disk = self.disk
        return disk.coming_bytes() if isinstance(disk, SpillDiskStore) else 0

    def _newest_first(self) -> None:
        """The whole tier is about to go: turn the eviction order round, so the newest checkpoint (the one that serves
        the next turn) reaches the writer while it has room. The caller holds the lock and empties the tier."""
        for key in list(self._exact_cache):
            self._exact_cache.move_to_end(key, last=False)
        # "shortest first" is for a part of the tier; all of it goes in the order made here
        self._exact_cache.draining = True
        self._exact_cache.protected_to_back()

    def shed_ram(self, want_bytes: int) -> int:
        """Drop idle RAM entries, oldest first, until ``want_bytes`` are freed (or nothing idle
        is left); returns the bytes freed. Exact checkpoints leave through the spilling
        dictionary, so with an SSD tier they are written to disk, not lost. Leased blocks and
        the running requests' state are never touched."""
        import mlx.core as mx
        from mlx_vlm.apc import _cache_nbytes

        freed = 0
        with self.lock:
            if want_bytes >= sum(
                _cache_nbytes(e.prompt_cache) for e in self._exact_cache.values()
            ):
                self._newest_first()
            try:
                while freed < want_bytes and self._exact_cache:
                    # count what popitem evicted: it skips a protected front entry and takes the first unprotected one
                    _key, entry = self._exact_cache.popitem(last=False)
                    freed += _cache_nbytes(entry.prompt_cache)
                    self.stats.evictions += 1
                    self.stats.memory_evictions += 1
            finally:
                self._exact_cache.draining = False
            while freed < want_bytes:
                block = self._free_head
                while block is not None and block.block_hash is None:
                    block = block.next
                if block is None:
                    break
                self._free_remove(block)
                freed += block.resident_bytes()
                self.hash_table.pop(block.block_hash, None)
                block.block_hash = None
                block.token_ids = ()
                block.release_components()
                self._free_push(block)
                self.stats.evictions += 1
                self.stats.memory_evictions += 1
        if freed:
            self._note_shared()
            mx.clear_cache()
        return freed

    def _handoff_bound_bytes(self, size: int = 0) -> int:
        """The RAM bound on outstanding eviction handoffs, scaled to the evicted entry.

        ``min(tier // 2, max(tier // 4, 2 * size))`` -- the Claude lead's decision of
        2026-12-10 (rsi/READY-T3-0.md). The writer holds an evicted entry's arrays until it
        finishes writing them -- exactly as long as the inline write would have held them --
        and they are active memory, so the headroom reading has them. The bound caps how much writer-held RAM a BURST can pile up while the
        single writer thread is behind.

        The old flat ``tier // 4`` (8 GiB at the 32 GiB production tier) held at most ONE deep
        handoff with headroom (8192 - 7076 = 1116 MiB left): production deep entries are
        6.3-8.1 GiB, so a second concurrent deep eviction during a burst always overflowed --
        and overflow used to mean an inline write on the request thread (3.3-28 s per store,
        the residual stall class of the 12-09/12-10 era). ``2 * size`` guarantees two
        same-size deep handoffs fit (outstanding S + size S = 2S <= bound); the ``tier // 2``
        cap keeps the pile-up from passing half the tier at absurd entry sizes.

        Past this bound nothing is written inline either (``_spill_past_bound``): whether the
        entry may be dropped is checked there, not assumed. The single-entry escape (hand off when ``outstanding == 0`` regardless of
        size) is unchanged: a lone handoff is RAM-neutral vs the inline write (same arrays,
        same hold duration, the reading already counts them). The rejected alternative
        (wait for the in-flight handoff when the lane is busy) cannot meet the no-store-over-
        200 ms target: waiting IS blocking, and the remaining write of a multi-GiB giant is
        seconds. Measured, not assumed: the A/B history is in rsi/READY-T3-0.md.
        """
        tier = max(0, int(self.memory_max_bytes))
        return min(tier // 2, max(tier // 4, 2 * size))

    def _spill(self, key, entry) -> None:
        disk = self.disk
        if not isinstance(disk, SpillDiskStore):
            return
        try:
            gap = self._eviction_deferred_gap(key, entry)
            if gap is not None:
                self._note_persist_deferred(entry.token_ids, gap, entry.prompt_cache)
                logger.info("APC: eviction deferred, the disk has %d tokens fewer", gap)
                return
            # Three outcomes for an evicted entry (the queue is the write-behind lane):
            #   1. it FITS the queue -> enqueued for the writer (the normal path);
            #   2. it does NOT fit (the multi-GiB deep-context case: the queue bound is 1 GiB
            #      and the queue is not empty, so the drain's alone-pass cannot take it) ->
            #      handed to the writer when the lane is FREE (outstanding == 0: RAM-neutral
            #      vs the inline write, so a single entry of any size hands off; production
            #      deep entries reach 8.7 GiB) or while outstanding + size stays within the
            #      entry-scaled bound (_handoff_bound_bytes(size), which fits two same-size
            #      deep handoffs), the queue bound raised for this thread only to cover
            #      pending+size;
            #   3. past the bound (``_spill_past_bound``): dropped only if a longer checkpoint covers it, else handed
            #      off under a wider bound; the request thread never writes a multi-GiB file itself.
            # The handoff mark is cleared by _finish_write either way.
            t0 = time.perf_counter()
            try:
                from mlx_vlm.apc import _cache_nbytes

                size = _cache_nbytes(entry.prompt_cache)
                room = int(disk.queue_max_bytes) - int(disk.pending_bytes)
                outstanding = disk.handoff_outstanding_bytes()
                bound = self._handoff_bound_bytes(size)
                if size <= room:
                    disk.write_now(
                        key, entry.token_ids, entry.extra_hash, entry.prompt_cache
                    )
                elif outstanding == 0 or outstanding + size <= bound:
                    self._hand_off(disk, key, entry, size)
                else:
                    self._spill_past_bound(disk, key, entry, size)
                disk.note_leaving(key, size)
            finally:
                self._store_spill_ms = (
                    getattr(self, "_store_spill_ms", 0.0)
                    + (time.perf_counter() - t0) * 1e3
                )
        except Exception as e:
            logger.warning("APC: SSD spill failed (%s)", e)

    def _hand_off(self, disk: SpillDiskStore, key, entry, size: int) -> None:
        """Queue an evicted entry the queue has no room for; its bytes count as outstanding until written."""
        # Mark-leak pre-check (production: this disabled the handoff fix from 20:11:06 -- 41+ written-inline events per
        # 30 min with zero errors): _enqueue_shard returns True via its path.exists() dedup when the entry's file is
        # ALREADY on disk -- no enqueue, so _finish_write never fires and the mark below would never be cleared: the lane
        # stays busy forever, every later oversize eviction inlines, and the outstanding==0 escape never fires again. The
        # entry is already persisted -- skip handoff AND the write.
        if not disk._shard_path(disk._exact_id_for(key)).exists():
            with disk.alone_in_queue(int(disk.pending_bytes) + size):
                # mark-before-write_now stays: the writer could complete between enqueue and mark; a late mark would
                # survive _finish_write's pop.
                disk._mark_handoff(key, size, len(entry.token_ids))
                if not disk.write_now(
                    key, entry.token_ids, entry.extra_hash, entry.prompt_cache
                ):
                    # save_exact_cache's empty-payload guard returned False: nothing was enqueued, _finish_write will
                    # never fire -- unmark now (the mark would stick exactly like the exists-dedup leak).
                    disk._unmark_finished([key])
        if disk.handoff_outstanding_bytes() > 0:
            logger.info(
                "APC: evicted %d MiB handed to the SSD writer (queue %d/%d MiB)",
                size >> 20,
                int(disk.pending_bytes) >> 20,
                int(disk.queue_max_bytes) >> 20,
            )

    def _supersede_exempt(self) -> set:
        """Checkpoints a longer one never replaces: shared heads, retained prompt ends, branch points."""
        with self._plock:
            return set(self._head_keys) | set(self._retention) | set(self._anchors)

    def _eviction_deferred_gap(self, key, entry) -> int | None:
        """The tokens an ordinary eviction leaves unwritten, or None when it writes.

        With no shorter disk/queued prefix it must write, even for a conversation
        shorter than the threshold. Protected endpoints and a complete RAM drain
        are durable as before; neither is an ordinary small-gain eviction.
        """
        if not self.persist_min_gain or self._exact_cache.draining:
            return None
        if key in self._supersede_exempt():
            return None
        gap = self._persist_gap(entry.token_ids, entry.extra_hash)
        return gap if gap is not None and 0 < gap < self._eviction_gain() else None

    def _eviction_gain(self) -> int:
        """Tokens the SSD may be behind when the RAM copy goes. A store may wait for ``persist_min_gain``: RAM still has
        the rest. After an eviction the conversation's next turn computes it, so this bound is that wait, at the prefill
        speed this model was measured at (before the first measurement a slow one)."""
        return min(self.persist_min_gain, int(EVICT_WAIT_S * self._prefill_rate()))

    def _prefill_rate(self) -> float:
        return getattr(self.disk, "prefill_tps", 0.0) or DEFAULT_PREFILL_TPS

    def _covered_elsewhere(self, disk: SpillDiskStore, key, entry) -> bool:
        """``entry`` may be dropped: a longer checkpoint of its key space (in RAM, being written or stored) starts with
        its tokens and can serve what it serves. A cache that cannot be cut back serves only prompts that contain all of
        it, so there the SSD supersede's rule applies (``superseded_prefixes``). Two token probes per checkpoint; the
        lists are compared only where both match. Nothing is read from disk (an unparsed file does not count)."""
        ids, extra_hash = entry.token_ids, entry.extra_hash
        n = len(ids)
        protected = self._supersede_exempt()
        with self._plock:
            now = time.monotonic()
            protected |= {
                kh
                for kh, exp in self.__dict__.get("_supersede_kept", {}).values()
                if exp > now
            }
        protected.add(self.__dict__.get("_retry_anchor"))
        if n == 0 or key in protected:
            return False
        last, mid = int(ids[n - 1]), int(ids[n // 2])
        candidates: dict = {}

        def offer(k, other, extra) -> None:
            if extra == extra_hash and len(other) > n:
                if int(other[n - 1]) == last and int(other[n // 2]) == mid:
                    candidates[k] = other

        with self.lock:
            for k, e in self._exact_cache.items():
                offer(k, e.token_ids, e.extra_hash)
        serve = disk.__dict__.get("_serve")
        if serve is not None:
            with serve[0]:
                flying = list(serve[1].items())
            for k, (other, _pc, extra) in flying:
                offer(k, other, extra)
        with disk._index_lock:
            stored = set(disk._exact_index)
        for k, (_path, meta) in list(
            disk.__dict__.get("_exact_meta_by_hash", {}).items()
        ):
            if meta is not None and k in stored:
                offer(k, meta[0], meta[1])
        if not candidates:
            return False
        head = _compact(ids)
        if _upstream_apc._dense_checkpoint_trimmable(entry.prompt_cache, n):
            return any(
                np.array_equal(_compact(other[:n]), head)
                for other in candidates.values()
            )

        # A non-cuttable entry is dropped exactly when an UNPROTECTED longer
        # prefix lies inside a still longer cover. Find that witness first: the
        # old implementation compared the prompt with every checkpoint, then
        # compared every pair (even protected ones). Eviction callers already
        # hold self.lock, so merely moving the scan outside its local with is
        # not enough. A growing conversation now needs two prefix comparisons,
        # independent of its checkpoint count; an all-protected set needs none.
        for k, inside in sorted(candidates.items(), key=lambda item: len(item[1])):
            if k in protected:
                continue
            size = len(inside)
            covers = [
                other
                for other in candidates.values()
                if len(other) > size
                and int(other[size - 1]) == int(inside[size - 1])
                and int(other[size // 2]) == int(inside[size // 2])
            ]
            if not covers or not np.array_equal(_compact(inside[:n]), head):
                continue
            prefix = _compact(inside)
            if any(np.array_equal(_compact(other[:size]), prefix) for other in covers):
                return True
        return False

    def _spill_past_bound(self, disk: SpillDiskStore, key, entry, size: int) -> None:
        """The writer is behind past the eviction bound. A checkpoint a longer one covers is dropped. Any other goes to
        the writer up to ``max(tier // 2, 2 * size)`` while free memory stays above the reserve. A
        write already queued is never taken back."""
        ids = entry.token_ids
        if disk._shard_path(disk._exact_id_for(key)).exists():
            return  # on disk already: nothing is lost
        if self._covered_elsewhere(disk, key, entry):
            self.dropped_unpersisted += 1
            self.dropped_covered += 1
            logger.info(
                "APC: evicted %d MiB not written, the SSD writer is behind: a longer checkpoint serves its %d tokens",
                size >> 20,
                len(ids),
            )
            return
        bound = max(max(0, int(self.memory_max_bytes)) // 2, 2 * size)
        outstanding = disk.handoff_outstanding_bytes()
        # what the writer holds stays in memory: past the tier's bound only while the machine has its reserve
        room = self._memory_headroom() >= self.memory_reserve_bytes
        if outstanding == 0 or (outstanding + size <= bound and room):
            self._hand_off(disk, key, entry, size)
            return
        self.dropped_unpersisted += 1
        self.dropped_lost += 1
        logger.warning(
            "APC: a %d-token checkpoint (%d MiB) is lost: the SSD writer is behind with %d MiB (bound %d MiB%s) and no "
            "other checkpoint serves its tokens; its conversation prefills again",
            len(ids),
            size >> 20,
            outstanding >> 20,
            bound >> 20,
            "" if room else ", free memory under the reserve",
        )

    def _drain_unpersisted(self, blocking: bool = True) -> None:
        """Queue the stored checkpoints the SSD writer has not been given yet, newest first, as far as the queue
        has room. Called by every store and whenever the writer finishes a file with the queue empty: without the
        second trigger an entry that found the queue busy (a prompt-end checkpoint behind the 112 MiB head file)
        stayed unqueued until the next store, and the next store's own larger entry took the empty queue first
        (Flash-Next 65K: the final checkpoint never reached the disk before a SIGKILL)."""
        disk = self.disk
        if not isinstance(disk, SpillDiskStore):
            return
        # the writer thread never waits for this lock (a store holding the manager lock could wait for the writer):
        # it leaves a note and the store that holds the lock drains again before it returns
        retry = False
        while True:
            if not self._persist_lock.acquire(blocking=blocking):
                self._drain_again = True
                return
            try:
                if retry:
                    self._drain_again = False  # the drain below serves the note
                self._drain_unpersisted_locked(disk)
                while self._drain_again:
                    self._drain_again = False
                    self._drain_unpersisted_locked(disk)
            finally:
                self._persist_lock.release()
            # a note left after the loop's last test but before the release would otherwise be lost
            if not self._drain_again:
                return
            blocking = False
            retry = True

    def _drain_unpersisted_locked(self, disk) -> None:
        room = int(disk.queue_max_bytes) - int(disk.pending_bytes)
        for k in reversed(list(self._unpersisted)):  # newest first
            with self.lock:
                entry = self._exact_cache.get(k)
                if k in self._unproved:
                    continue  # its rows may never be written; it is asked for again when that is known
                # taken under the lock: re-pointing changes the entry's cells in place
                cells = None if entry is None else _owned_cells(entry.prompt_cache)
            if entry is None:  # superseded or evicted (eviction spilled it)
                self._unpersisted.pop(k, None)
                continue
            from mlx_vlm.apc import _cache_nbytes

            size = int(_cache_nbytes(entry.prompt_cache))
            alone = size > room and int(disk.pending_bytes) == 0
            if size > room and not alone:
                continue  # no queue room: retried at the next store, or at close()
            room -= size
            self._unpersisted.pop(k, None)
            # A checkpoint larger than the whole queue (a 32K checkpoint is over the 1 GiB default)
            # goes alone into an empty queue: the queue holds references to the entry's own arrays,
            # not copies, so the bound adds no memory, and without this such a checkpoint reached the
            # SSD only at close(), never after a crash or SIGKILL.
            with disk.alone_in_queue(size) if alone else contextlib.nullcontext():
                queued = disk.write_now(
                    k,
                    entry.token_ids,
                    entry.extra_hash,
                    entry.prompt_cache if cells is None else cells,
                )
            if queued:
                self.persist_queued += 1

    def _note_persist_deferred(self, token_ids, gap: int, prompt_cache) -> None:
        self.persist_deferred += 1
        _engagement.count("apc_persist_deferred")
        disk = self.disk
        if prompt_cache is not None and isinstance(disk, SpillDiskStore):
            # Telemetry must not change a persistence decision for a cache whose
            # serializer cannot describe its footprint.
            try:
                self.persist_avoided_estimate_bytes += disk.estimate_append_bytes(
                    prompt_cache, len(token_ids), len(token_ids) - gap, token_ids
                )
            except Exception:
                logger.debug(
                    "APC: deferred-write size estimate unavailable", exc_info=True
                )

    def _write_due(self, token_ids, extra_hash, prompt_cache=None) -> bool:
        """Is this stored checkpoint worth an SSD write now? Only when it extends the longest one already on disk (or
        in the writer's queue) by ``persist_min_gain`` tokens: each write rewrites the recurrent state and the tail
        (hundreds of MiB), and a crash that loses the difference re-prefills fewer tokens than that. A deferred
        RAM entry is written by a complete drain or close(), and by an ordinary eviction
        when its next turn would wait for it (``_eviction_gain``)."""
        return self._due(
            token_ids,
            prompt_cache,
            self.persist_min_gain,
            self._persist_gap(token_ids, extra_hash),
        )

    def _oversized_write_due(self, token_ids, extra_hash, prompt_cache=None) -> bool:
        """The same for a checkpoint RAM cannot hold: the disk copy is all its next turn has, so the bound is the wait of
        an eviction, and not less than the write itself takes when it is done on the calling (MLX) thread."""
        gain = self._eviction_gain()
        gap = self._persist_gap(token_ids, extra_hash)
        if not _OWNED_SNAPSHOT.get() and prompt_cache is not None:
            try:
                n = len(token_ids)
                have = n - (gap or n)
                size = self.disk.estimate_append_bytes(prompt_cache, n, have, token_ids)
                gain = max(gain, int(size / OVERSIZED_WRITE_BPS * self._prefill_rate()))
            except Exception:
                logger.debug("APC: write size estimate unavailable", exc_info=True)
        return self._due(token_ids, prompt_cache, min(gain, self.persist_min_gain), gap)

    def _due(self, token_ids, prompt_cache, gain: int, gap: int | None) -> bool:
        if not self.persist_min_gain or not isinstance(self.disk, SpillDiskStore):
            return True
        gap = len(token_ids) if gap is None else gap
        due = gap >= gain
        if not due:
            self._note_persist_deferred(token_ids, gap, prompt_cache)
            self.disk.last_write_deferred_gap = gap
            logger.info("APC: write deferred, the disk has %d tokens fewer", gap)
        return due

    def _persist_gap(self, token_ids, extra_hash) -> int | None:
        """Tokens past the longest shorter SSD/queued prefix, or None without one.

        The serving map also holds the writer's active payload after it left the
        queue. It has the same owned snapshot and lifetime as a queued write.
        """
        disk = self.disk
        if not isinstance(disk, SpillDiskStore):
            return None
        tokens = tuple(map(int, token_ids))
        n, extra = len(tokens), int(extra_hash)
        found = disk.find_exact_prefix(
            tokens,
            extra_hash=extra,
            max_prefix_tokens=n - 1,
            block_size=self.block_size,
        )
        have = found[1] if found else 0
        queued = disk.queued_prefix_writes(tokens, extra, 0, n - 1)
        have = max([have, *(q[0] for q in queued)])
        serve = disk.__dict__.get("_serve")
        if serve is not None:
            with serve[0]:
                flying = list(serve[1].values())
            for other, _cache, other_extra in flying:
                if (
                    int(other_extra) == extra
                    and have < len(other) < n
                    and starts_with(tokens, other)
                ):
                    have = len(other)
        if found and 0 < n - have < self.persist_min_gain:
            # it is now this conversation's restart point: the budget must not see it as old
            disk.keep_recent(found[0])
        return n - have if have else None

    def _persist_behind(self, key) -> Exception | None:
        """Queue a just-stored checkpoint (and any earlier one the queue had no room for) to the
        SSD writer thread. Never blocks the request: the write is the writer thread's (atomic
        temp file + rename, the budget's cap and free-space reserve apply), and a full queue
        only postpones the entry to the next store. A checkpoint a newer one superseded is gone
        from RAM and is not written. Entries already on disk are deduplicated by the store,
        so ``close()`` never writes them twice. Returns the error of a write that could not be queued."""
        disk = self.disk
        if not isinstance(disk, SpillDiskStore):
            return None
        t_start = time.perf_counter()
        queued_before = self.persist_queued
        with self.lock:
            entry = self._exact_cache.get(key)
        try:
            due = entry is None or self._write_due(
                entry.token_ids, entry.extra_hash, entry.prompt_cache
            )
            with self._persist_lock:
                if due:
                    self._unpersisted[key] = None
                self._drain_unpersisted()
            t_plans = time.perf_counter()
            self._save_span_plans()
            logger.info(
                "APC write-behind: store queued %d file(s) in %.1f ms "
                "(span plans %.1f ms), pending %.0f MiB, %d unqueued, wall %.3f",
                self.persist_queued - queued_before,
                (time.perf_counter() - t_start) * 1e3,
                (time.perf_counter() - t_plans) * 1e3,
                disk.pending_bytes / 2**20,
                len(self._unpersisted),
                time.time() % 1000,
            )
        except Exception as e:
            logger.warning("APC: write-behind failed (%s)", e)
            return e
        return None

    def _demote(self, key, entry) -> None:
        """A HOT entry was evicted: it moves to WARM (compact form in RAM) when there is one and
        to SSD otherwise. Lossy WARM keeps the SSD copy exact, so the exact bytes go to SSD now."""
        warm = self.warm
        if warm is None:
            self._spill(key, entry)
            return
        self._settle_warm()
        with self._plock:
            born = self._born.get(key, 0)
            head = key in self._head_keys
        if warm.lossy:
            self._spill(key, entry)  # exact states stay the SSD's invariant
        try:
            taken = warm.demote(key, entry, born=born, head=head)
        except Exception as e:
            logger.warning("APC warm: demotion failed (%s)", e)
            taken = False
        self.observation.event(
            "demotion" if taken else "rejection",
            key,
            len(entry.token_ids),
            "warm",
            "lru" if taken else "warm_capacity_or_encode",
        )
        if not taken and not warm.lossy:
            self._spill(key, entry)

    def _settle_warm(self) -> None:
        """Absorb finished compressions; entries the WARM budget pushes out go to SSD (lossless
        mode: decoded back to exact arrays) or are dropped (lossy mode: SSD already has them)."""
        warm = self.warm
        if warm is None:
            return
        for key, ent in warm.drain():
            self.observation.event(
                "eviction", key, len(ent.token_ids), "warm", "warm_budget"
            )
            if warm.lossy:
                warm.stats.dropped += 1
                continue
            try:
                cache = warm.decode_entry(ent)
            except Exception as e:
                warm.stats.corrupt += 1
                logger.warning("APC warm: evicted entry unusable (%s), dropped", e)
                continue
            self._spill(key, _Held(ent.token_ids, ent.extra_hash, cache))
            warm.stats.evicted_to_ssd += 1
        for key, inf in warm.failed():
            self._spill(key, _Held(inf.entry_tokens, inf.extra_hash, inf.prompt_cache))

    def _is_fresh_tip(self, key) -> bool:
        """SPEC-66 eviction guard, SPEC-67 B2 activity semantics (read by ObservedCache.popitem
        under the manager lock): True while ``key`` is a conversation's newest checkpoint AND
        the conversation has been active within the registered idle bound
        (YUNSHU_APC_CONVERSATION_IDLE_S — its last store or last exact serve refreshed the
        record). Advisory and lock-free — a failed read only falls back to the old eviction
        order."""
        tips = self.__dict__.get("_fresh_tips")
        if not tips:
            return False
        ts = tips.get(key)
        if ts is None:
            return False
        try:
            from . import settings

            bound = float(settings.get("YUNSHU_APC_CONVERSATION_IDLE_S"))
        except Exception:
            bound = 1800.0  # the registered default; settings.py is the single source
        return time.monotonic() - float(ts) <= bound

    def _note_fresh_tip(self, key) -> None:
        """Record a checkpoint as its conversation's newest and REFRESH its activity
        (SPEC-67 B2): the guard protects it from budget eviction while the conversation has
        been active within YUNSHU_APC_CONVERSATION_IDLE_S of this record. Called at store and
        at exact serve — a live conversation keeps its tip protected turn after turn."""
        if _BACKGROUND.get():
            return
        tips = self.__dict__.setdefault("_fresh_tips", collections.OrderedDict())
        tips[key] = time.monotonic()
        while len(tips) > _FRESH_TIPS_MAX:
            tips.popitem(last=False)

    def _disk_superseded_by(self, cache_hash, tokens, extra_hash) -> None:
        """A checkpoint reached the SSD tiers: the checkpoints of earlier requests that are
        prefixes of it (the conversation grew past them) are garbage there too, exactly as in
        RAM; without this a tier fills with stale copies of every session and the cache the next
        request needs is the one LRU pushes out first. Heads are kept, and so is anything this
        process did not store or restore itself (it may serve another session).

        SPEC-67 defect-1 retention (lead 16:3x, bounded): EXACTLY ONE older prefix per
        conversation — the newest superseded one — is kept while the conversation is inside the
        activity guard (YUNSHU_APC_CONVERSATION_IDLE_S from its latest store). An edited
        conversation's tip diverges mid-entry and Qwen4 checkpoints are not prefix-trimmable
        (prefix_trimmable: 0 on every production file), so without a kept older prefix the
        lookup has NO boundary at or below the mismatch to fall back to (production 14:29:52:
        prompt 69571, tip 69354 diverging at 69180, hit 0). After the bound the kept prefix
        falls back to normal eviction — retention is exemption from the supersede drop only,
        never from the disk budget's LRU (which takes old entries first)."""
        keep_for = self.keep_prior_for
        if keep_for is not None and tuple(tokens) == keep_for[: len(tokens)]:
            return  # a next-turn rehearsal does not retire the request just served
        with self._plock:
            newest = self._born.get(cache_hash)
        heads = self._supersede_exempt()
        disk = self.disk
        if newest is None or disk is None:
            return
        tokens = tuple(map(int, tokens))
        try:
            from . import settings

            bound = float(settings.get("YUNSHU_APC_CONVERSATION_IDLE_S"))
        except Exception:
            bound = 1800.0
        kept = self.__dict__.setdefault("_supersede_kept", {})
        now = time.monotonic()
        dropped = 0
        candidates = []
        for h in disk.exact_prefixes_of(tokens, extra_hash, exclude=cache_hash):
            if h in heads:
                continue
            with self._plock:
                born = self._born.get(h)
                if born is None:
                    # SPEC-66: no store birth — a pruned old entry this process restored is
                    # still superseded garbage (its restore generation says when the process
                    # last saw it); only a file neither stored nor restored here is external
                    # and kept (it may serve another session).
                    born = self.__dict__.get("_restore_births", {}).get(h)
            if born is None or born >= newest:
                continue
            candidates.append(h)

        def _stored_len(h):
            try:
                path = disk._exact_index.get(h)
                meta = disk._exact_meta(h, path) if path is not None else None
                return len(meta[0]) if meta is not None else 0
            except Exception:
                return 0

        # The retention: the longest candidate (the newest superseded one). A retention of the
        # SAME conversation (its kept entry is one of this tip's older prefixes) is replaced —
        # exactly one per conversation; other conversations' retentions stand; expired ones are
        # purged first (their entry is an ordinary candidate again).
        drop, keep_hash = superseded_prefixes(candidates, _stored_len, ())
        if keep_hash is not None:
            with self._plock:
                for k in [
                    k for k, (kh, exp) in kept.items() if kh in candidates or exp <= now
                ]:
                    del kept[k]
                kept[cache_hash] = (keep_hash, now + bound)
        else:
            with self._plock:
                for k in [k for k, (_kh, exp) in kept.items() if exp <= now]:
                    del kept[k]
        for h in drop:
            if disk.drop_exact(h):
                dropped += 1
                with self._plock:
                    self._born.pop(h, None)
                    self.__dict__.get("_restore_births", {}).pop(h, None)
        if dropped:
            self.disk_superseded += dropped
            logger.debug(
                "APC: dropped %d superseded SSD checkpoint(s)%s",
                dropped,
                "; kept one older prefix for an edited fallback"
                if keep_hash is not None
                else "",
            )

    def _note_disk_hit(self, tokens, n, extra_hash) -> int:
        """A checkpoint came back from an SSD tier: the restore generation is recorded SEPARATELY
        from the store birth, and it is a head when it ends the system turn.

        SPEC-66 (lead 02:4x): a restore must NOT re-birth an entry into ``_born`` — the supersede
        drop rule protects ``born >= newest``, so re-birthing an old entry at the restoring
        request's generation made it supersede-proof forever while the conversation's real tips
        were dropped: the self-reinforcing pin (production 12-19/20: the 201375-token entry was
        restored every turn and never retired while tips stored every turn hit 0). The restore
        record only says "this process restored it at generation G" — the drop rule retires it
        once a longer checkpoint covers it, exactly as this docstring always intended."""
        key: int = _sequence_hash(
            tuple(map(int, tokens[:n])), extra_hash, self.block_size
        )
        with self._plock:
            restores = self.__dict__.setdefault(
                "_restore_births", collections.OrderedDict()
            )
            restores[key] = self._generation
            while len(restores) > _RESTORE_BIRTHS_MAX:
                restores.popitem(last=False)
            if self.head_marker is not None and self.head_boundary(tokens) == n:
                self._head_keys.add(key)
        return key

    def _promote_warm(
        self, tokens, extra_hash, max_prefix_tokens, min_prefix_tokens
    ) -> None:
        """If WARM holds a longer reusable prefix than HOT, decode it into HOT so the regular
        lookup serves it (the same exact states a HOT hit would use in lossless mode)."""
        warm = self.warm
        self._promoted = None
        if warm is None:
            return
        self._settle_warm()
        max_len = len(tokens) - 1
        if max_prefix_tokens is not None and max_prefix_tokens > 0:
            max_len = min(max_len, int(max_prefix_tokens))
        hot_best = 0
        with self.lock:
            for entry in self._exact_cache.values():
                n = len(entry.token_ids)
                if (
                    entry.extra_hash == extra_hash
                    and hot_best < n <= max_len
                    and starts_with(tokens, entry.token_ids)
                ):
                    hot_best = n
        found = warm.find(tokens, extra_hash, max_len, max(min_prefix_tokens, hot_best))
        if found is None:
            return
        key, n, where = found
        if self.disk is not None:
            # a longer prefix on SSD wins the lookup anyway: decoding this one would be wasted
            longer = self.disk.find_exact_prefix(
                tokens,
                extra_hash=extra_hash,
                max_prefix_tokens=max_prefix_tokens,
                min_prefix_tokens=n,
                block_size=self.block_size,
            )
            if longer is not None:
                return
        # HOT room is settled before the WARM copy is taken: take() removes it, so a failed
        # promotion afterwards would destroy the only (lossless) copy.
        size = warm.peek_nbytes(key)
        if size is None:
            return
        if size > self.memory_max_bytes or not self._make_room(size, retain_bytes=size):
            return  # no HOT room: the entry stays in WARM, the lookup goes on to SSD / recompute
        t0 = time.perf_counter()
        if where == "inflight":
            inf = warm.take_inflight(key)
            if inf is None:
                return
            cache, born, head = inf.prompt_cache, inf.born, inf.head
        else:
            try:
                got = warm.take(key)
            except Exception:
                return  # corrupt: dropped, the lookup goes on to SSD / recompute
            if got is None:
                return
            cache, ent = got
            born, head = ent.born, ent.head
        from mlx_vlm.apc import APCExactCacheEntry

        with self.lock:
            self._exact_cache[key] = APCExactCacheEntry(
                tokens[:n], int(extra_hash), cache
            )
            self._exact_cache.move_to_end(key)
            while len(self._exact_cache) > self._exact_cache_max:
                self._exact_cache.popitem(last=False)
        with self._plock:
            self._born[key] = born
            if head:
                self._head_keys.add(key)
        self.observation.event("promotion", key, n, "ram", "warm_hit")
        self._promoted = (n, (time.perf_counter() - t0) * 1000.0)

    # Explicit checkpoints restore only under the split plan they were written with
    # (_Coordinator.lookup), so the receipts persist next to the SSD tier's entries.
    _SPAN_PLANS_FILE = "span_plans.json"

    def _load_span_plans(self) -> None:
        try:
            raw = json.loads((self.disk.dir / self._SPAN_PLANS_FILE).read_text())
            plans = {int(k): tuple(map(int, v)) for k, v in raw.items()}
        except (OSError, ValueError, TypeError, AttributeError):
            return
        self._span_plans.update(list(plans.items())[-_BORN_MAX:])

    def _save_span_plans(self) -> None:
        path = self.disk.dir / self._SPAN_PLANS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        data = {str(k): list(v) for k, v in self._span_plans.items()}
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)

    def _spill_on_close(self, key, entry) -> None:
        """Queue resident arrays even if eviction's handoff budget is occupied."""
        from mlx_vlm.apc import _cache_nbytes

        disk = self.disk
        if not isinstance(disk, SpillDiskStore):
            return
        try:
            size = int(_cache_nbytes(entry.prompt_cache))
            with self._persist_lock:
                with disk.alone_in_queue(int(disk.pending_bytes) + size):
                    if not disk.write_now(
                        key, entry.token_ids, entry.extra_hash, entry.prompt_cache
                    ):
                        logger.warning(
                            "APC: shutdown checkpoint was not queued (%d tokens)",
                            len(entry.token_ids),
                        )
        except Exception:
            logger.warning(
                "APC: shutdown checkpoint could not be queued", exc_info=True
            )

    def close(self) -> None:
        """Write what is still resident so the cache survives a restart."""
        # The engine calls close on the MLX thread. A rooted manager must not
        # retain a conversation's standing arrays after its runner unregisters.
        self.__dict__.pop("_standing", None)
        prefetcher = self.__dict__.get("_prefetcher")
        if prefetcher is not None:
            prefetcher.shutdown()
        if isinstance(self.disk, SpillDiskStore):
            with self.lock:
                entries = list(self._exact_cache.items())
            # newest first, within a time budget: a service stop must not hang on a
            # 32 GiB cache; what does not fit in the budget is simply re-prefilled later
            deadline = time.monotonic() + stop_budget.limit(CLOSE_FLUSH_SECONDS)
            for key, entry in reversed(entries):
                if time.monotonic() > deadline:
                    logger.info("APC: shutdown spill budget spent; rest stays RAM-only")
                    break
                self._spill_on_close(key, entry)
            if self.warm is not None and not self.warm.lossy:
                self.warm.wait_idle(max(1.0, deadline - time.monotonic()))
                self._settle_warm()
                for key, ent in reversed(list(self.warm.entries.items())):
                    if time.monotonic() > deadline:
                        break
                    try:
                        cache = self.warm.decode_entry(ent)
                    except Exception:
                        continue
                    self._spill_on_close(
                        key, _Held(ent.token_ids, ent.extra_hash, cache)
                    )
            # Wait for an already-running idle hook and prevent it from admitting
            # postponed work while the remaining queue is cancelled.
            with self._persist_lock:
                self.disk.drain_on_close()
            try:
                self._save_span_plans()
            except OSError:
                logger.warning(
                    "APC: could not save the explicit split plans", exc_info=True
                )
        if self.warm is not None:
            self.warm.close()
        super().close()

    # ── policy ─────────────────────────────────────────────────────────
    def coordinator(self, model: Any) -> APCCoordinator:
        return _Coordinator(self, model)

    @property
    def aligned_points(self) -> bool:
        """Checkpoints are restricted to a grid: the 64-aligned split-invariant one or the atom grid."""
        return bool(self.prefill_alignment or self.prefill_grid)

    def on_alignment(self, n: int) -> bool:
        if self.prefill_alignment:
            return n > 0 and n % self.prefill_alignment == 0
        return self.prefill_grid.on(n) if self.prefill_grid else n > 0

    def align_prefill_boundary(self, n: int) -> int:
        alignment = self.prefill_alignment
        if alignment:
            return n // alignment * alignment
        return self.prefill_grid.floor(n) if self.prefill_grid else n

    def tail_cut(self, token_ids, after: int = 0) -> int:
        """The off-grid length at which a cold prefill of this prompt also ends a forward (0: none).

        Only a grid layer (not split-invariant) has one: its restore points are the grid, so a resent prompt
        re-ran the partial atom after the last grid point. Cutting the prompt one guard token short makes that
        length a point every cold run of the same prompt shares, so a hit at it runs the spans a miss ran.
        ``after``: where this request's prefill starts (an off-grid hit, e.g. the previous reply's decode cache): the span
        left to cut must be long from there, or a follow-up turn would pay a single-token forward for nothing."""
        grid = self.prefill_grid
        if grid is None or self.prefill_alignment:
            return 0
        n = len(token_ids) - self.exact_cache_guard_tokens
        start = max(grid.floor(n), int(after))
        if n < self.exact_cache_min_tokens or n - start < TAIL_CUT_MIN_TOKENS:
            return 0
        return int(n)

    def _tail_key(self, token_ids, n: int) -> int:
        return _sequence_hash(tuple(map(int, token_ids[:n])), 0, self.block_size)

    def register_tail_cut(self, token_ids, n: int) -> None:
        """Remember ``token_ids[:n]`` as a tail cut of a prompt being prefilled (its store is allowed off the grid)."""
        cuts = self.__dict__.setdefault("_tail_cuts", collections.OrderedDict())
        key = self._tail_key(token_ids, n)
        cuts.pop(key, None)
        cuts[key] = n
        while len(cuts) > _TAIL_CUTS_MAX:
            cuts.popitem(last=False)

    def is_tail_cut(self, token_ids, n: int | None = None) -> bool:
        """``token_ids[:n]`` (the whole of it by default) is a registered tail cut."""
        cuts = self.__dict__.get("_tail_cuts")
        if not cuts:
            return False
        n = len(token_ids) if n is None else n
        return cast(bool, cuts.get(self._tail_key(token_ids, n)) == n)

    def _learn_state_bytes(self, prompt_cache) -> None:
        """The recurrent-state bytes of one checkpoint: the layers that hold no K/V rows (GDN / linear-attention state)."""
        from mlx_vlm.apc import _cache_nbytes

        with contextlib.suppress(Exception):
            self._state_bytes = sum(
                _cache_nbytes([c])
                for c in prompt_cache
                if getattr(c, "keys", None) is None
            )

    def fork_points(self, final: int) -> list[int]:
        """Interior checkpoint lengths below a prompt's tips: multiples of one spacing (a multiple of the 2048-token prefill atom, at least
        FORK_MIN_SPACING, large enough for at most FORK_MAX_POINTS points), each on the prefill alignment so a restore there is exact."""
        if not self.aligned_points or final < 2 * FORK_MIN_SPACING:
            return []
        atom = 2048
        state = FORK_STATE_ASSUMED if self._state_bytes is None else self._state_bytes
        points = (
            FORK_MAX_POINTS
            if state <= 0
            else max(1, min(FORK_MAX_POINTS, FORK_STATE_BUDGET // state))
        )
        spacing = max(FORK_MIN_SPACING, -(-final // (points + 1) // atom) * atom)
        return [
            p
            for p in range(spacing, final - atom + 1, spacing)
            if self.exact_cache_min_tokens <= p < final and self.on_alignment(p)
        ]

    def register_fork_points(self, token_ids, points) -> None:
        """Remember ``token_ids[:p]`` for each point as an interior fork point of a prompt being prefilled (RAM only: not written to the SSD)."""
        cuts = self.__dict__.setdefault("_fork_cuts", collections.OrderedDict())
        for p in points:
            key = self._tail_key(token_ids, p)
            cuts.pop(key, None)
            cuts[key] = p
        while len(cuts) > _FORK_CUTS_MAX:
            cuts.popitem(last=False)

    def is_fork_point(self, token_ids) -> bool:
        cuts = self.__dict__.get("_fork_cuts")
        if not cuts:
            return False
        return cast(
            bool, cuts.get(self._tail_key(token_ids, len(token_ids))) == len(token_ids)
        )

    def has_tail_cut_length(self, n: int) -> bool:
        return n in self.__dict__.get("_tail_cuts", {}).values()

    def head_boundary(self, token_ids) -> int:
        """Token index where the first user turn starts (the end of the system turn)."""
        if self.head_marker is None:
            return 0
        a, b = self.head_marker
        arr = ids_array(token_ids)
        if arr is not None:
            with hit_stages.stage("boundaries"):
                i = head_boundary_index(arr, a, b)
            return self.align_prefill_boundary(i) if i else 0
        return self._head_boundary_loop(token_ids)

    def _head_boundary_loop(self, token_ids) -> int:
        assert self.head_marker is not None
        a, b = self.head_marker
        n = len(token_ids)
        if n >= 2 and token_ids[0] == a and token_ids[1] == b:
            return 0
        for i in range(1, n - 1):
            if token_ids[i] == a and token_ids[i + 1] == b:
                return self.align_prefill_boundary(i)
        return 0

    def last_user_boundary(self, token_ids) -> int:
        """Token index where the last user turn starts (0: no marker, or it is the first turn)."""
        if self.head_marker is None:
            return 0
        a, b = self.head_marker
        for i in range(len(token_ids) - 2, 0, -1):
            if token_ids[i] == a and token_ids[i + 1] == b:
                return i
        return 0

    def resident_prefix_len(self, token_ids, extra_hash=0) -> int:
        """Longest resident exact checkpoint that is a prefix of ``token_ids`` (no MLX work)."""
        tokens = tuple(token_ids)
        best = 0
        with self.lock:
            for entry in self._exact_cache.values():
                n = len(entry.token_ids)
                if (
                    best < n <= len(tokens)
                    and entry.extra_hash == extra_hash
                    and tokens[:n] == tuple(entry.token_ids)
                ):
                    best = n
        return best

    def checkpoint_ready(self, token_ids, extra_hash):
        """Publication receipt without cloning/evaluating a checkpoint."""
        if extra_hash is None:
            return False
        self._expire_boundaries()
        tokens = tuple(token_ids)
        key = _sequence_hash(tokens, extra_hash, self.block_size)
        with self.lock:
            entry = self._exact_cache.get(key)
            return bool(
                entry is not None
                and entry.token_ids == tokens
                and entry.extra_hash == extra_hash
            )

    def protect_boundary(self, token_ids, extra_hash, duration):
        key = _sequence_hash(tuple(token_ids), extra_hash, self.block_size)
        self._retention[key] = (time.monotonic() + duration, duration)
        # Only resident/bookkept entries need intent. Bound descriptor memory.
        if len(self._retention) > _BORN_MAX:
            self._retention = {
                k: v for k, v in self._retention.items() if v[0] > time.monotonic()
            }

    def touch_boundary(self, token_ids, extra_hash):
        key = _sequence_hash(tuple(token_ids), extra_hash, self.block_size)
        if key in self._retention:
            duration = self._retention[key][1]
            self._retention[key] = (time.monotonic() + duration, duration)

    def _expire_boundaries(self):
        """A client cache TTL (Claude Code's 5 minutes) is a hint on a local engine, not an expiry.

        The deadline only ends the protection against superseding / eviction; the checkpoint stays restorable until the RAM / SSD
        budgets and LRU evict it (Anthropic's TTL is "at least"). Dropping it at lookup made an agent that paused past the TTL
        re-prefill 138-300K tokens cold (51-160 s). Each lapsed deadline is counted and logged once."""
        now = time.monotonic()
        expired = [k for k, (deadline, _) in self._retention.items() if deadline <= now]
        for key in expired:
            _, duration = self._retention.pop(key)
            self.ttl_lapsed = getattr(self, "ttl_lapsed", 0) + 1
            logger.info(
                "APC: client cache TTL of %s s lapsed for a checkpoint (kept; evicted only by the budgets); %d lapsed so far",
                int(duration),
                self.ttl_lapsed,
            )

    def begin_request(self) -> None:
        with self._plock:
            self._generation += 1
            origins = self.__dict__.setdefault(
                "_console_generations", collections.OrderedDict()
            )
            origins[self._generation] = self.observation.request_id
            while len(origins) > 1024:
                origins.popitem(last=False)
            if (
                len(self._born) > _BORN_MAX
            ):  # bookkeeping only: forget the oldest generations
                cut = self._generation - _BORN_KEEP_GENERATIONS
                self._born = {k: g for k, g in self._born.items() if g >= cut}

    def divergence_point(self, token_ids, keep: bool = True) -> int:
        """Aligned length of the longest prefix this prompt shares with a recent, different prompt.

        Two sessions of one client share a long head (instructions, tools) and then differ in a
        per-session field (working directory, a hash in a header). Neither the system-turn end nor
        the prompt end is a reusable checkpoint across them, so the first request that diverges
        from a recent prompt checkpoints the shared prefix for every later session. A prompt that
        extends a recent one (the next turn of one conversation) is not a divergence. The answer is
        fixed per prompt, so every checkpoint_lengths call of one request agrees.

        ``keep`` is the row's ``cache_store``: a prompt that is not to be stored gets its answer and is not remembered as a
        recent one, so it neither stays here nor pushes another out.
        """

        # the whole sequence is hashed: two prompts sharing length, head and tail (a changed
        # middle) must not share an answer
        key = (len(token_ids), hash(tuple(token_ids)))
        with self._plock:
            memo = self.__dict__.setdefault(
                "_divergence_memo", collections.OrderedDict()
            )
            recent = self.__dict__.setdefault(
                "_recent_prompts", collections.deque(maxlen=8)
            )
            if key in memo:
                best, kept = memo[key]
                if keep and not kept:  # sent again, and now it may be kept
                    recent.append(np.asarray(token_ids, dtype=np.int64))
                    memo[key] = (best, True)
                return int(best)
            cur = np.asarray(token_ids, dtype=np.int64)
            best = 0
            for prev in recent:
                m = min(len(prev), len(cur))
                diff = np.flatnonzero(prev[:m] != cur[:m])
                n = int(diff[0]) if diff.size else m
                if n < len(prev) and n < len(cur):
                    best = max(best, self.align_prefill_boundary(n))
            if keep:
                recent.append(cur)
            memo[key] = (best, keep)
            while len(memo) > 16:
                memo.popitem(last=False)
            return best

    def note_head(self, head_tokens, extra_hash: int = 0) -> None:
        with self._plock:
            self._head_prefixes.add(_prefix_id(head_tokens))

    def _store_counters(self) -> tuple[int, int, int]:
        """(memory skips, exact stores, rejects): what a store's own bookkeeping says about it."""
        s = self.stats
        return (s.memory_skips, s.exact_stores, s.rejects)

    #: the word of the last store that answered False (``_store_refusal``); None: it took it, or never reached a store
    last_store_refusal: str | None = None
    # An idle runner may retain the refused reply just as it did when this
    # condition was misreported as a disk refusal (B-641).
    last_store_deferred = False
    #: the refusals that only say there was no room: what was offered is sound
    NO_ROOM_REFUSALS = frozenset(
        {"no room in the memory budget", "spilled to the disk, which refused it"}
    )

    def _store_refusal(self, n: int, before: tuple[int, int, int]) -> str:
        """One word for why the upstream store answered False (SPEC-131 item 6: 336064, 355264 and
        357184 tokens on 12-26 logged ``ok=False`` and nothing else). The upstream returns a bare
        False from five places; the counters around the call say which one ran. Read-only: the store
        itself is untouched, so what gets stored cannot change."""
        skips, stores, rejects = self._store_counters()
        if not n:
            return "empty"
        if n < self.exact_cache_min_tokens:
            return f"shorter than the store minimum {self.exact_cache_min_tokens}"
        if self._exact_cache_max <= 0 and self.disk is None:
            return "no tier to store in"
        if rejects > before[2]:
            return "the prompt cache cannot be cloned"
        if skips > before[0]:
            if self.disk is None:
                return "no room in the memory budget"
            gap = getattr(self.disk, "last_write_deferred_gap", None)
            if stores == before[1] and gap is not None:
                self.last_store_deferred = True
                return f"deferred, the disk has {gap} tokens fewer"
            return (
                "spilled to the disk, which refused it"
                if stores == before[1]
                else "spilled"
            )
        return "unknown"

    def store_exact_cache(self, token_ids, prompt_cache, **kwargs) -> bool:
        """Store a checkpoint, then bring the retained anchors under their budget.

        Every store supersedes earlier checkpoints and so can create or keep an anchor that
        pins a K/V buffer (the cold decode-cache store keeps the prefill checkpoint below it
        and shares nothing, so no sharing call enforced the budget): the one place that
        enforces it is the end of every store.
        """
        learn = getattr(
            getattr(getattr(self, "disk", None), "validator", None), "learn", None
        )
        phases: dict = {}
        phase_token = _LOOKUP_PHASES.set(phases)
        t_all = time.perf_counter()
        if learn is not None:
            with _phase("learn"):
                learn(
                    prompt_cache
                )  # the SSD validator learns each layer's geometry from the live caches it will see read back
        try:
            return self._store_exact_cache(token_ids, prompt_cache, **kwargs)
        finally:
            # An owned store comes from a flush or a decode publication that enforces once its whole
            # batch is stored (finish_anchor_sharing / share_anchor_rows): mid-batch the incoming
            # buffer the anchors were re-pointed at is not stored yet and would count as pinned.
            if not kwargs.get("_owned"):
                with _phase("enforce"):
                    self.enforce_anchor_budget()
            self._note_shared(self.__dict__.pop("_stored_key", None))
            _LOOKUP_PHASES.reset(phase_token)
            total = time.perf_counter() - t_all
            if total >= 0.05:
                logger.info(
                    "APC store phases (%d tokens): total %.0f ms = %s, other %.0f ms",
                    len(token_ids),
                    total * 1000,
                    ", ".join(f"{k} {v * 1000:.0f}" for k, v in phases.items()),
                    (total - sum(phases.values())) * 1000,
                )

    def _store_exact_cache(
        self,
        token_ids,
        prompt_cache,
        *,
        extra_hash=0,
        _generation=None,
        _owned=False,
        _any_length=False,
    ) -> bool:
        n = len(token_ids)
        self.last_store_deferred = False
        if (
            self.aligned_points
            and not self.on_alignment(n)
            and not _any_length
            and not self.is_tail_cut(token_ids)
        ):
            return False
        # a fork point neither takes evicting room nor thins earlier checkpoints: only the request's tip store supersedes
        fork_store = not _any_length and self.is_fork_point(token_ids)
        if fork_store:
            # an interior fork point only ever takes free room: it never evicts a tip, an anchor or another prompt's checkpoint to fit
            from mlx_vlm.apc import _cache_nbytes

            free = self._own_max_bytes - self.resident_bytes()
            if self.share is not None and (room := self.share.free_room()) is not None:
                free = min(free, room)
            if _cache_nbytes(prompt_cache) > free:
                return False
        _engagement.count(
            "finite_state_publish"
        )  # the publish gate ran for this checkpoint
        try:
            require_finite_recurrent_state(prompt_cache, tokens=n)
        except NonFiniteStateError:
            # A recurrent (GDN) state that overflowed to inf/nan in fp16 would poison every
            # request that restores it, forever: never publish it.
            self.stats.record_reject("non_finite_state", tokens=n)
            logger.warning(
                "APC: not storing a %d-token checkpoint with a non-finite recurrent state",
                n,
            )
            return False
        if _generation is not None:
            self.observation.request_id = self.__dict__.get(
                "_console_generations", {}
            ).get(_generation)
        with self._plock:
            # A deferred checkpoint belongs to the request that captured it,
            # even when another group began prefill before publication.
            gen = self._generation if _generation is None else _generation
            is_head = _prefix_id(token_ids) in self._head_prefixes
        if not fork_store:
            if self.kept_out(prompt_cache):
                self.stats.memory_skips += 1
                self.last_store_refusal = "no room in the memory budget"
                return False
            with _phase("supersede"):
                self._supersede(token_ids, extra_hash, gen, decode_tail=_any_length)
        # Retained anchors give up their own rows before the copy below is made, the way
        # the superseded checkpoints they replace were freed before it: re-point them at the
        # incoming cache (a view, no copy) and again at the stored copy once it exists.
        rebound: list[int] = []
        if not _owned:
            with _phase("anchors_before"):
                views = self.share_anchor_rows_lazy(token_ids, prompt_cache, extra_hash)
                rebound = list(self._last_shared_keys)
                if views:
                    import mlx.core as mx

                    try:
                        mx.eval(views)
                        self.anchors_proved()
                    finally:
                        # not yet: the anchors view a cache that is about to be copied and stored,
                        # and its bytes are not theirs; the budget is enforced once the copy exists
                        self.finish_anchor_sharing(enforce=False)
        key = _sequence_hash(tuple(map(int, token_ids)), extra_hash, self.block_size)
        if not fork_store:
            self._stored_key = key
        # recorded first: a checkpoint too big for RAM is written to the SSD inside the call
        # below, and the write hook needs its generation to tell what it supersedes
        with self._plock:
            had = key in self._born
            self._born[key] = gen
            # The checkpoint being stored is the newest of its chain, not an anchor: a registration left by an earlier request that stored the
            # same tokens (its reply cache superseded them) would count the new entry against the anchor byte budget, and the budget drops the
            # largest anchor, this one, before any request can restore it (Flash-Next: 28672 of 29975 restored, then 0)
            self._anchors.pop(key, None)
            self._anchor_sig.pop(key, None)
            self._kv_share.pop(key, None)  # a re-stored key holds its own rows again
            if is_head:
                self._head_keys.add(key)
        before_rejects = self.stats.rejects
        # A checkpoint bigger than the RAM ceiling would live only on the SSD tier — or
        # nowhere when the tier's reserve gate blocks the spill. The ceiling is load-time
        # policy (a 1 GiB hot tier while the tier's volume looked healthy); re-check the
        # tier's real health here and hold the entry in RAM the way the engine's own
        # no-tier budget does ("so long checkpoints are not dropped"). The system-headroom
        # check inside _make_room remains the binding gate; the write-behind persist still
        # queues the disk copy when the tier can take it.
        from mlx_vlm.apc import _cache_nbytes

        size = int(_cache_nbytes(prompt_cache))
        # its own ceiling, not what the caches of the other models leave of it
        if size > self._own_max_bytes and self._tier_unreliable(size):
            self._raise_ram_ceiling(size)
        token = _OWNED_SNAPSHOT.set(bool(_owned))
        adm = _ADMISSION.set(True)
        t_store = time.perf_counter()
        self._store_spill_ms = self._store_room_ms = 0.0
        # SPEC-66: record the incoming checkpoint as its conversation's newest BEFORE the
        # upstream store — the store's own budget/count eviction runs inside and must see it
        # protected, or the guard would evict the entry being stored. A rejected store leaves
        # a stale record: harmless (the guard only matters for keys in the cache, and the
        # idle bound ages records out). Fork points keep their designed place at the front: they
        # are RAM-only views and byte pressure takes them first.
        if not self.is_fork_point(token_ids):
            self._note_fresh_tip(
                _sequence_hash(tuple(map(int, token_ids)), extra_hash, self.block_size)
            )
        counters = self._store_counters()
        if isinstance(self.disk, SpillDiskStore):
            self.disk.last_write_deferred_gap = None
        try:
            with _phase("upstream_store"):
                ok = super().store_exact_cache(
                    token_ids, prompt_cache, extra_hash=extra_hash
                )
        except Exception:
            self._drop_anchor_keys(rebound)  # they pin the live buffers of a row
            raise
        finally:
            _ADMISSION.reset(adm)
            _OWNED_SNAPSHOT.reset(token)
        store_ms = (time.perf_counter() - t_store) * 1e3
        self.last_store_refusal = None if ok else self._store_refusal(n, counters)
        logger.info(
            "APC store: %d tokens ok=%s%s in %.1f ms (owned snapshot %s)%s",
            n,
            bool(ok),
            "" if ok else f" ({self.last_store_refusal})",
            store_ms,
            bool(_owned),
            # where a slow store went: making room (evicting, freeing buffers) and the SSD writes of the
            # entries it evicted that this thread did itself
            f" [make room {self._store_room_ms:.1f} ms, of it evicted entries written inline"
            f" {self._store_spill_ms:.1f} ms]"
            if store_ms >= 100
            else "",
        )
        if ok and not _any_length and not self.is_fork_point(token_ids):
            self._learn_state_bytes(prompt_cache)
        if ok and self.is_fork_point(token_ids):
            # an interior fork point is the first thing byte pressure takes: it sits at the oldest end of the LRU, before the tips and the anchors
            with self.lock:
                if key in self._exact_cache:
                    self._exact_cache.move_to_end(key, last=False)
        unwritten: Exception | None = None
        if ok and self.persist_on_store and not self.is_fork_point(token_ids):
            with _phase("persist_queue"):
                unwritten = self._persist_behind(key)
        if not ok and not had:
            with self._plock:
                self._born.pop(key, None)
                if is_head:
                    self._head_keys.discard(key)
        if rebound:
            if ok:
                # the anchors view the incoming (live) cache: move them onto the stored copy
                with _phase("anchors_after"):
                    self.share_anchor_rows(token_ids, extra_hash)
            else:
                self._drop_anchor_keys(rebound)  # never pin a buffer that is not stored
        reject_reason = (
            "below_min_tokens"
            if n < self.exact_cache_min_tokens
            else "capacity_or_storage"
        )
        if not ok and self.stats.rejects > before_rejects:
            reject_reason = (self.stats.last_reject or {}).get("reason", reject_reason)
        self.observation.event(
            "admission" if ok else "rejection",
            key,
            n,
            "ram" if key in self._exact_cache else "ssd" if ok else "none",
            "stored" if ok else reject_reason,
        )
        if unwritten is not None and device_failure(unwritten):
            # the entry is good, its evaluation was waited for; the rows whose work was queued beside the copy must know
            raise unwritten
        return bool(ok)

    def _tier_unreliable(self, size):
        """Whether the SSD tier cannot be relied on to take a ``size``-byte write right now.

        The engine picks the RAM tier's budget once, at load: a 1 GiB hot tier while the
        tier's volume looks healthy (``_apc_ssd_room_ok``: free space above the reserve by
        ``_SSD_MIN_ROOM_GIB``), else up to 32 GiB so long checkpoints are not dropped.
        Free space hovers at the reserve all day on a full volume, so a tier that looked
        healthy at load can gate every spill by store time — and a checkpoint the ceiling
        refuses and the gate refuses exists nowhere: every follow-up turn re-prefills from
        cold (2026-12-08 production: ~55 s per 174K-token turn; one lookup read 4.6 GB back
        off a cold page cache in 71.5 s). Mirror the load-time check and the per-write gate
        (``DiskBudget.allow_write``) here, read-only."""
        disk = self.disk
        if disk is None:
            return True
        budget = getattr(disk, "budget", None)
        if budget is None:
            return False  # cannot query: keep the historical behaviour
        try:
            free = budget.free()
            reserve = budget.reserve()
        except OSError:
            return True
        return bool(
            getattr(budget, "paused", False)
            or free - reserve < _SSD_MIN_ROOM_GIB * GIB
            or free - size < reserve
        )

    def _raise_ram_ceiling(self, size):
        """Raise the RAM ceiling so a checkpoint bigger than it can be retained.

        The same policy as the engine's no-tier budget branch: the ceiling is policy, and
        the system-headroom check inside ``_make_room`` stays the binding gate — when memory
        is truly tight the store still fails and the spill path (or the drop) proceeds as
        before. Bounded at a quarter of the machine (``_MAX_SHARE``), like the auto budget.
        Once raised it stays: entries are bounded by LRU and headroom, and a ceiling that
        dropped again would evict the very checkpoints this keeps."""
        from . import settings

        if settings.get("YUNSHU_APC_MEMORY_GB") is not None:
            return  # the user's fixed budget also holds when the SSD is unavailable
        need = (
            size
            + self.memory_reserve_bytes
            + max(self._prefill_reserve_bytes, size)
            + GIB
        )
        cap = int(_MAX_SHARE * total_memory_bytes())
        old = self._own_max_bytes
        new = min(max(old, need), cap)
        if new > old:
            self.memory_max_bytes = new
            logger.info(
                "APC: RAM ceiling raised %.2f -> %.2f GiB to hold a %.2f GiB checkpoint "
                "(SSD tier unreliable: reserve gate, paused, or below the load-time room); "
                "system headroom still gates retention",
                old / GIB,
                new / GIB,
                size / GIB,
            )

    def release_superseded(
        self, token_ids, extra_hash: int = 0, *, _generation=None
    ) -> None:
        """Drop the RAM checkpoints ``token_ids`` supersedes before its copy exists."""
        # a fork point supersedes nothing (see _store_exact_cache)
        if self.is_fork_point(token_ids):
            return
        with self._plock:
            gen = self._generation if _generation is None else _generation
        self._supersede(token_ids, extra_hash, gen)

    def _supersede(
        self, token_ids, extra_hash: int, gen: int, decode_tail: bool = False
    ) -> None:
        """Thin the checkpoints of earlier requests that are prefixes of this one.

        A longer checkpoint makes the earlier ones redundant for a linear follow-up, but an
        agent that retries, edits an earlier turn or forks a sub-agent branches somewhere
        inside the old conversation, and only an earlier checkpoint can serve that. The chain
        of earlier checkpoints is therefore kept at geometric spacing (see ``anchor_gap``)
        instead of dropped: a branch loses at most about a third of the shared prefix and the
        retained set stays a handful of checkpoints. Anchors sit at the oldest end of the LRU,
        so the byte and entry budgets evict them before anything newer.
        """
        tokens = tuple(map(int, token_ids))
        if self.is_tail_cut(tokens):
            return  # a resend point one token short of a prompt: the grid checkpoints before it still serve a sibling prompt
        keep_for = self.keep_prior_for
        if keep_for is not None and tokens == keep_for[: len(tokens)]:
            # A next-turn rehearsal prefills a conversation nobody has asked for yet: it must
            # not thin the checkpoints of the request that was just served, or a retry or
            # regenerate of that same request (an identical prompt) finds its final checkpoint
            # gone and restores from an older anchor (release gate agent.restart_idle: 28159 of
            # 41375 cached).
            return
        with self._plock:
            protected = set(self._head_keys) | set(self._retention)
            if _BACKGROUND.get():
                protected |= {
                    k
                    for k in list(self.__dict__.get("_fresh_tips") or ())
                    if self._is_fresh_tip(k)
                }
            anchors = dict(self._anchors)
            anchor_sig = dict(self._anchor_sig)
        chain: dict[int, int] = {}  # candidate key -> length
        dropped_by_filter: dict[int, int] = {}
        with self.lock:
            for key, entry in self._exact_cache.items():
                stored = entry.token_ids
                if (
                    entry.extra_hash != extra_hash
                    or len(stored) >= len(tokens)
                    or key in protected
                    or self._born.get(key, gen) >= gen
                    or not starts_with(tokens, stored)
                ):
                    continue
                chain[key] = len(stored)
        if self.prefill_stride:
            # Hybrid state is only exact at a position every request runs a forward boundary
            # at (a stride multiple or a semantic boundary): any other anchor could not be
            # restored without changing the recurrence's numerical spans.
            semantic = self.semantic_boundaries(tokens)
            stride = self.prefill_alignment or self.prefill_stride
            # a reply stored after another request counts its own prompt's checkpoint as an earlier one: that point
            # (a tail cut, one token short of a prompt) is off the grid and stays for the re-ask
            own = (
                max(
                    (n for n in chain.values() if self.is_tail_cut(tokens, n)),
                    default=0,
                )
                if decode_tail
                else 0
            )
            dropped_by_filter = {
                k: n
                for k, n in chain.items()
                if n != own
                and not (
                    self.on_alignment(n)
                    if self.prefill_grid
                    else (n % stride == 0 or n in semantic)
                )
            }
            for k in dropped_by_filter:
                del chain[k]
        for key, n in anchors.items():
            if key not in chain and key not in protected and n < len(tokens):
                sig = anchor_sig.get(key)
                if sig is not None and sig != (tokens[n - 1], tokens[n // 2]):
                    continue
                if _sequence_hash(tokens[:n], extra_hash, self.block_size) == key:
                    chain[key] = n
        keep = set(thin_chain(chain, len(tokens)))
        if decode_tail and chain:
            # a reply cache (prompt + reply, off the grid) restores only a prompt that continues its reply, so it does not cover
            # the prompt-end checkpoint of the request it answers: an identical re-ask restores that checkpoint (12288 of a
            # 12507-token prompt), not the older anchor the thinning would leave (10240)
            newest = max(chain, key=chain.__getitem__)
            if newest not in keep:
                keep.add(newest)
                _engagement.count("apc_decode_tail_kept_prompt_checkpoint")
            # the retry anchor: the byte budget of retained anchors must not drop it, or a hybrid model's 1 GB checkpoint (the largest anchor) is gone
            # after every reply and the re-ask restores an older grid point (Flash-Next 30K: 28672 instead of 29952). One entry, so the overshoot is
            # bounded by one checkpoint; memory pressure (_make_room) can still evict it.
            self._retry_anchor = newest
            # and the place in front of its last question: the next one is asked behind the same conversation
            parts = self.__dict__.get("_part_keys", {})
            parted = max(
                (k for k in chain if k in parts), key=chain.__getitem__, default=None
            )
            if parted is not None:
                keep.add(parted)
        hit = self._last_hit
        if (
            hit is not None
            and hit[1] == extra_hash
            and len(hit[0]) < len(tokens)
            and tokens[: len(hit[0])] == hit[0]
        ):
            # the checkpoint the last request restored: a retry of that request (the same
            # prompt again) restores exactly this one, bit for bit; the chain thinning would
            # drop it (33034 between 32768 and 33314 at the 2048 spacing)
            keep.add(_sequence_hash(hit[0], extra_hash, self.block_size))
        chain.update(dropped_by_filter)
        dropped = 0
        with self.lock:
            for key in chain:
                if key in keep:
                    continue
                if self._exact_cache.pop(key, None) is not None:
                    dropped += 1
                # _born stays: a copy of this checkpoint may still be on the SSD, and the
                # disk supersede needs its generation to know it is an earlier request's
        with self._plock:
            for key in chain:
                if key in keep:
                    # kept past RAM eviction on purpose: an anchor also protects its warm / SSD copy from the disk supersede (the signature makes it O(1) here; _BORN_KEEP bounds the count)
                    n = chain[key]
                    self._anchors[key] = n
                    self._anchor_sig[key] = (tokens[n - 1], tokens[n // 2])
                else:
                    self._anchors.pop(key, None)
                    self._anchor_sig.pop(key, None)
            if len(self._anchors) > _BORN_KEEP:
                self._anchors = dict(list(self._anchors.items())[-_BORN_KEEP:])
            if len(self._anchor_sig) > len(self._anchors):
                self._anchor_sig = {
                    k: v for k, v in self._anchor_sig.items() if k in self._anchors
                }
            held = set(self._head_keys) | set(self._retention) | set(self._anchors)
        if self.warm is not None:
            dropped += self.warm.supersede(tokens, extra_hash, gen, held)
        if dropped:
            _engagement.count("apc_evicted_superseded", dropped)
            logger.debug("APC: superseded %d earlier checkpoint(s)", dropped)

    def _resident_bytes_locked(self) -> int:
        """Resident bytes with a K/V buffer shared by several checkpoints counted once."""
        saved, pinned = self._share_accounting()
        held = _pinned_beyond_views(
            self._exact_cache, self._kv_share, self._pinned_roots()
        )
        return int(max(0, super()._resident_bytes_locked() - saved + pinned + held))

    def evictable_bytes(self) -> int:
        """The entries' own rows, a shared buffer once: what admission counts on the cache to give back. It is not a
        promise: the rows of a checkpoint whose buffer a running row still owns free nothing when the checkpoint goes.
        ``resident_bytes`` also counts the rest of the buffers the aliased checkpoints keep alive, for the cache's own
        eviction only."""
        with self.lock:
            logical = super()._resident_bytes_locked()
            saved, pinned = self._share_accounting()
            return int(max(0, logical - saved + pinned))

    def _share_accounting(self) -> tuple[int, int]:
        """(bytes viewed rather than owned, bytes of root buffers held only through views)."""
        cache = self._exact_cache
        for key in [k for k in self._kv_share if k not in cache]:
            del self._kv_share[key]
        saved = sum(v for _, v in self._kv_share.values())
        used = {root for root, _ in self._kv_share.values()}
        for root in [r for r in self._roots if r not in used]:
            del self._roots[root]
        return saved, sum(self._pinned_roots().values())

    def _pinned_roots(self) -> dict:
        """Root buffers held only through views (a root whose owner is still a normal entry is in the logical total)."""
        cache = self._exact_cache
        return {
            root: self._roots.get(root, 0)
            for root, _ in self._kv_share.values()
            if root not in cache or root in self._kv_share
        }

    def anchor_bytes(self) -> int:
        """Bytes the retained anchors own: their state plus K/V rows no newer checkpoint holds."""
        from mlx_vlm.apc import _cache_nbytes

        with self.lock:
            _, pinned = self._share_accounting()
            own = 0
            memo = self._nbytes_memo
            for key in self._anchors:
                entry = self._exact_cache.get(key)
                if entry is not None:
                    cached = memo.get(key)
                    if cached is None or cached[0]() is not entry:
                        # Size metadata must not pin an evicted checkpoint's arrays.
                        cached = (weakref.ref(entry), _cache_nbytes(entry.prompt_cache))
                        memo[key] = cached
                    own += cached[1] - self._kv_share.get(key, (0, 0))[1]
            for key in [k for k in memo if k not in self._anchors]:
                del memo[key]
            return max(0, own + pinned)

    def held_buffers(self) -> int:
        """How many Metal buffers the cache keeps alive, one buffer two checkpoints alias counted once.

        The count Metal refuses on (``[metal::malloc] Resource limit (...) exceeded``) is a number of
        buffers, not a number of bytes, and Python cannot read it back (``mlx.core.metal`` offers
        memory getters only). This is what the cache itself can say about it: how much of that number
        is ours. Read under the lock, so it never sees an entry half dropped.
        """
        with self.lock:
            leaves: set = set()
            seen: set = set()
            for entry in self._exact_cache.values():
                _cache_buffers(getattr(entry, "prompt_cache", None), seen, leaves)
            return len(leaves)

    def anchor_budget_bytes(self) -> int:
        return min(
            ANCHOR_BUDGET_MAX_BYTES, int(ANCHOR_BUDGET_FRACTION * self.memory_max_bytes)
        )

    def _drop_anchor_keys(self, keys) -> None:
        with self.lock:
            for key in keys:
                self._exact_cache.pop(key, None)
        with self._plock:
            for key in keys:
                self._anchors.pop(key, None)
                self._anchor_sig.pop(key, None)

    def _disk_holds(self, key: int) -> bool:
        """The SSD tier holds a written copy of the checkpoint ``key`` (a queued or refused write does not count)."""
        disk = self.disk
        if disk is None:
            return False
        try:
            with disk._index_lock:
                if key in disk._exact_index:
                    return True
            return any(key in tier.index for tier in getattr(disk, "lower", ()))
        except Exception:
            return False

    def _drop_anchor(self, forget: bool = True, require_disk: bool = False) -> bool:
        """Evict the retained anchor that owns the most bytes (ties: the shortest).

        ``forget=False`` drops only its RAM entry and keeps it registered: that registration is what
        protects its SSD copy from the disk supersede, so a branch point evicted by the budget still
        restores from the SSD (and stays in the chain thinning, which forgets it when it is redundant).

        Anchors whose K/V rows are views of a newer checkpoint cost only their recurrent
        state; one that still owns its rows is the expensive one, so shedding by owned bytes
        keeps the cheap branch points instead of wiping the chain shortest-first.
        """
        from mlx_vlm.apc import _cache_nbytes

        with self.lock:
            live = []
            for k, n in self._anchors.items():
                entry = self._exact_cache.get(k)
                if entry is None or k in self._head_keys:
                    continue
                if not forget and k == getattr(self, "_retry_anchor", None):
                    continue  # the byte budget (forget=False) spares the retry anchor
                if not forget and require_disk and not self._disk_holds(k):
                    continue  # no SSD copy to restore it from (the write was skipped or failed): dropping it loses it everywhere
                own = (
                    _cache_nbytes(entry.prompt_cache) - self._kv_share.get(k, (0, 0))[1]
                )
                live.append((-own, n, k))
            if not live:
                return False
            _, _, key = min(live)
            self._exact_cache.pop(key, None)
        if forget:
            with self._plock:
                self._anchors.pop(key, None)
                self._anchor_sig.pop(key, None)
        return True

    def enforce_anchor_budget(self) -> int:
        dropped = 0
        budget = self.anchor_budget_bytes()
        before = self.anchor_bytes()
        # an anchor is shed from RAM on the premise that its SSD copy restores it: without a written copy it is kept, up to a hard cap
        # (a quarter of the APC byte budget) past which memory wins and it is dropped as before
        while before > budget and self._drop_anchor(forget=False, require_disk=True):
            dropped += 1
            before = self.anchor_bytes()
        hard = max(budget, self.memory_max_bytes // 4)
        while before > hard and self._drop_anchor(forget=False):
            dropped += 1
            before = self.anchor_bytes()
        if dropped:
            logger.info(
                "APC anchors: dropped %d over the %d MiB budget, %d MiB retained",
                dropped,
                budget >> 20,
                before >> 20,
            )
        return dropped

    def release_idle_checkpoints(self) -> dict:
        """Give every idle checkpoint back and return the buffers the cache went from holding to holding.

        Called when Metal has just refused an allocation for want of live buffers. That refusal is not
        a byte shortage, so the ledger's reclaim — which judges on bytes and never fires here — cannot
        answer it; the only thing that clears the count is handing buffers back. An idle checkpoint is
        one no running row references (``_head_keys``), that this request does not restore from
        (``_retry_anchor``), and that the SSD tier can restore (``require_disk=True``), so what goes is
        rebuilt from disk rather than lost; ``forget=False`` keeps its registration, which is what
        protects that copy from the disk supersede. The freed Metal buffers go back with
        ``release_freed_buffers`` for the next allocation to use.
        """
        before = self.held_buffers()
        with self._plock:
            idle = len(self._anchors)
        dropped = 0
        while self._drop_anchor(forget=False, require_disk=True):
            dropped += 1
        release_freed_buffers(1 << 40)
        after = self.held_buffers()
        if dropped:
            logger.info(
                "APC: gave %d idle checkpoint(s) back after a live-buffer refusal, %d -> %d buffers",
                dropped,
                before,
                after,
            )
        return {
            "dropped": dropped,
            "idle": idle,
            "buffers_before": before,
            "buffers_after": after,
        }

    def prepare_prefill(self, reserve_bytes: int) -> bool:
        """Admit a RAM hit without joining an unrelated bounded SSD write.

        The memory check still sees the writer's live tensors. If they prevent
        admission, retain upstream's flush-and-retry path to release them.
        Explicit disk flushes outside admission remain durability barriers.
        """
        token = _ADMISSION.set(True)
        try:
            ready = super().prepare_prefill(reserve_bytes)
        finally:
            _ADMISSION.reset(token)
        if ready:
            return True
        # Upstream's retry joins the whole writer queue to release its tensors (production 12-11: 2.4-2.6 s of one MLX-thread
        # admission, every other row's decode frozen with it). The round driver prefills whatever this returns, so the join
        # only frees the writer's bytes ~2 s sooner. It is worth that only when the machine itself is short (the free-memory
        # headroom, not the cache's own byte budget, is below the reserve) and the writer holds enough to close the gap.
        disk = self.disk
        held = int(
            getattr(disk, "pending_bytes", 0) or 0
        )  # an eviction handoff is in it
        required = self.memory_reserve_bytes + self._prefill_reserve_bytes
        self._headroom_memo = None
        room = self._memory_headroom()
        if held <= 0 or room >= required or room + held < required:
            return False
        return cast(bool, super().prepare_prefill(reserve_bytes))

    def _memory_headroom(self) -> int:
        room = int(super()._memory_headroom())
        disk = self.disk
        if isinstance(disk, SpillDiskStore):
            # Eviction handoffs are not taken off again: the writer holds live arrays, so the reading (working set less
            # active memory) does not count them as free, and subtracting them refused stores and restores twice over.
            # a resumable restore allocates its padded arrays over many rounds: what it has still to allocate is spoken for
            room -= disk.staged_headroom_adjust()
        return room + _PREPAID.get()

    def _make_room(self, allocation_bytes: int = 0, *, retain_bytes: int = 0) -> bool:
        """Evict anchors protectively before anything else, so they never raise the peak of a big
        request: the anchor pass drops RAM entries only (``forget=False``) and only for anchors the
        SSD tier can restore from (``require_disk=True``), so a budget-evicted branch point stays
        restorable instead of being forgotten everywhere (upstream kapitsa d36d71f8's slot rule,
        SPEC-46 L090). Anchors without a disk copy are left to the upstream LRU pass below, so
        eviction never stalls into a refusal.

        The anchor pass reads the free memory once (dropping anchors moves resident and headroom by the same bytes, so
        its target is unchanged); the upstream pass reads it again. Nothing is memoized across them: a memo held the writer's
        outstanding bytes, which the next read subtracted a second time, and predated the evictions of this very call, so a
        restore with room was refused (production 12-16..12-22: 32 of 33 refusals, about 300K tokens prefilled again each).
        """
        self.observation.reason = "memory_pressure"
        self._storing = retain_bytes > 0
        if retain_bytes > 0 and not self._shared_room(
            retain_bytes,
            self.memory_reserve_bytes + self._prefill_reserve_bytes + allocation_bytes,
        ):
            self._storing = False
            return False
        restore = _DISK_RESTORE.get()
        if restore is not None and retain_bytes == 0 and allocation_bytes > 0:
            # upstream's restore checks ask for twice the bytes (see _DISK_RESTORE). The reserve copy runs one cache entry
            # at a time here (_reserve_one_entry_at_a_time), so the peak is the checkpoint once plus one entry's copy:
            # before the load the bytes once, after it the growth past the loaded bytes, each with an eighth of slack
            # (an entry is at most a tenth of a Qwen4 checkpoint: 10 QSA layers + the MTP layer)
            once = allocation_bytes // 2
            slack = once // 8
            allocation_bytes = (
                once if restore[0] is None else max(0, once - restore[0])
            ) + slack
        t_room = time.perf_counter()
        if retain_bytes > 0 and _NO_ALLOCATION.get():
            allocation_bytes = (
                0  # the buffers exist already: no new allocation to find room for
            )
        try:
            # what was read, plus the bytes dropped since: the next pass's reading (None: it reads)
            headroom_now: int | None = None
            if self._anchors:
                headroom = self._memory_headroom()
                required = self.memory_reserve_bytes + (
                    self._prefill_reserve_bytes + allocation_bytes
                    if retain_bytes
                    else max(self._prefill_reserve_bytes, allocation_bytes)
                )
                dropped = 0
                with self.lock:
                    # once: recomputed from the shrinking resident bytes, a short headroom would never be met
                    before = self._resident_bytes_locked()
                    target = max(
                        0,
                        min(
                            self.memory_max_bytes - retain_bytes,
                            before + headroom - required,
                        ),
                    )
                while True:
                    with self.lock:
                        resident = self._resident_bytes_locked()
                    # protective drop first (SPEC-46 L090): RAM only, registration kept — the SSD
                    # copy stays restorable; no disk copy, no drop (the LRU pass below decides)
                    if resident <= target or not self._drop_anchor(
                        forget=False, require_disk=True
                    ):
                        break
                    dropped += 1
                if dropped:
                    release_freed_buffers(1 << 40)
                headroom_now = headroom + before - resident
            # An SSD restore replaces the prefill it would otherwise run, and the batch runner's memory admission already
            # reserved that prefill's working set for this request: upstream's required = reserve + max(prefill reserve,
            # allocation) counted it a second time (and observe_cache sizes it for the whole prompt), so a 360K-token
            # turn whose restore needed 1.1 GiB more was refused for a 30 GiB prefill reserve and prefilled cold
            # (production 12-12 06:03, headroom 17.9 GiB). Inside a restore only the restore's own bytes count.
            saved_reserve: int | None = None
            if restore is not None and retain_bytes == 0:
                saved_reserve, self._prefill_reserve_bytes = (
                    self._prefill_reserve_bytes,
                    0,
                )
            try:
                headroom_then = self._evict_counting_again(
                    allocation_bytes, retain_bytes, headroom_now
                )
                with self.lock:
                    # upstream counts the front entry and then popitem evicts the first unprotected one: line them up
                    self._exact_cache.protected_to_back()
                with self._first_headroom_read(headroom_then):
                    ok = cast(
                        bool,
                        super()._make_room(allocation_bytes, retain_bytes=retain_bytes),
                    )
            finally:
                if saved_reserve is not None:
                    self._prefill_reserve_bytes = saved_reserve
            if not ok and restore is not None:
                # why an SSD restore was refused, for the lookup's warning: required = reserve + max(prefill reserve,
                # allocation) against the system headroom, and the resident bytes against the RAM tier's cap
                with self.lock:
                    resident = self._resident_bytes_locked()
                self._room_refusal = (
                    f"needs {allocation_bytes / (1 << 30):.1f} GiB + reserve {self.memory_reserve_bytes / (1 << 30):.1f}"
                    f" (prefill reserve {(0 if saved_reserve is not None else self._prefill_reserve_bytes) / (1 << 30):.1f}), resident {resident / (1 << 30):.1f}"
                    f" of {self.memory_max_bytes / (1 << 30):.1f} GiB"
                )
            return ok
        finally:
            self.observation.reason = "superseded"
            self._storing = False
            self._store_room_ms = (
                getattr(self, "_store_room_ms", 0.0)
                + (time.perf_counter() - t_room) * 1e3
            )

    @contextlib.contextmanager
    def _first_headroom_read(self, value: int):
        """The next ``_memory_headroom()`` answers ``value``; later ones read again."""
        mine = self.__dict__.get("_memory_headroom")

        def restore() -> None:
            if mine is None:
                self.__dict__.pop("_memory_headroom", None)
            else:
                self.__dict__["_memory_headroom"] = mine

        def once() -> int:
            restore()
            return value

        self.__dict__["_memory_headroom"] = once
        try:
            yield
        finally:
            restore()

    def _evict_counting_again(
        self, allocation_bytes: int, retain_bytes: int, headroom: int | None = None
    ) -> int:
        """Upstream's LRU pass, one checkpoint at a time with the resident bytes counted again after each: a shared
        buffer is billed once, so upstream's running sum (less each entry's own rows) stays too high and empties the
        cache. Returns the headroom that gives upstream's pass, run next, the same target: what was read, plus the bytes
        dropped here. A second reading would not show bytes a running row still holds, and would evict for them again."""
        required = self.memory_reserve_bytes + (
            self._prefill_reserve_bytes + allocation_bytes
            if retain_bytes
            else max(self._prefill_reserve_bytes, allocation_bytes)
        )
        if headroom is None:
            headroom = self._memory_headroom()
        dropped = 0
        with self.lock:
            resident = before = self._resident_bytes_locked()
            target = max(
                0,
                min(
                    self.memory_max_bytes - retain_bytes, resident + headroom - required
                ),
            )
            if target == 0 and resident > 0:
                self._newest_first()
            try:
                while resident > target and self._exact_cache:
                    self._exact_cache.popitem(last=False)
                    self.stats.evictions += 1
                    self.stats.memory_evictions += 1
                    dropped += 1
                    resident = self._resident_bytes_locked()
            finally:
                self._exact_cache.draining = False
        if dropped:
            release_freed_buffers(1 << 40)
        return headroom + before - resident

    def stored_donor(self, tokens, extra_hash: int, generation):
        """The longest stored checkpoint extending ``tokens`` (same extra hash), shaped like a pending flush entry, or None."""
        tokens = tuple(map(int, tokens))
        n = len(tokens)
        best = None
        with self.lock:
            for entry in self._exact_cache.values():
                ids = entry.token_ids
                if (
                    entry.extra_hash == extra_hash
                    and len(ids) > n
                    and (best is None or len(ids) > len(best.token_ids))
                    # cheap probes first: a full compare slices n ids (450K on a long agent turn) per entry
                    and int(ids[n - 1]) == tokens[-1]
                    and int(ids[n // 2]) == tokens[n // 2]
                    and tuple(ids[:n]) == tokens
                ):
                    best = entry
        if best is None:
            return None
        return (tuple(best.token_ids), best.prompt_cache, extra_hash, [], generation)

    def register_prefix_share(
        self, tokens, donor_tokens, extra_hash: int, viewed: int, root_bytes: int
    ) -> None:
        """Count K/V rows a stored checkpoint holds as views of a longer one's buffer once, not twice."""
        with self.lock:
            key = _sequence_hash(tuple(map(int, tokens)), extra_hash, self.block_size)
            donor_key = _sequence_hash(
                tuple(map(int, donor_tokens)), extra_hash, self.block_size
            )
            if key not in self._exact_cache or donor_key not in self._exact_cache:
                return
            root = self._kv_share.get(donor_key, (donor_key, 0))[0]
            if root == donor_key:
                self._roots[root] = root_bytes
            self._kv_share[key] = (root, viewed)

    def share_anchor_rows(self, donor_tokens, extra_hash: int = 0) -> int:
        """Share rows with the checkpoint just stored, then bring anchors under their budget."""
        try:
            shared, views, freed = self._share_anchor_rows(donor_tokens, extra_hash)
            if views:
                import mlx.core as mx

                mx.eval(views)
                self.anchors_proved()
            return int(shared)
        finally:
            self._drop_unproved()
            self.enforce_anchor_budget()

    def share_anchor_rows_lazy(self, donor_tokens, donor_cache, extra_hash: int = 0):
        """Re-point anchors at a checkpoint that is still being copied (not yet stored).

        Done before the copy is evaluated, an anchor's own buffer is released at once, the
        way ``release_superseded`` releases what a checkpoint replaces, so the old and the new
        copy never coexist. Returns the views to evaluate with the copy; call ``anchors_proved`` when that
        evaluation has succeeded and ``finish_anchor_sharing`` in every case.
        """
        _, views, freed = self._share_anchor_rows(
            donor_tokens, extra_hash, donor_cache=donor_cache
        )
        self._lazy_freed = getattr(self, "_lazy_freed", 0) + freed
        return views

    def anchors_proved(self) -> None:
        """The buffer the re-pointed anchors view has been written: they are good again."""
        with self.lock:
            self._unproved.clear()

    def _drop_unproved(self) -> None:
        """Forget the anchors that were re-pointed at a buffer nobody has seen written (its evaluation failed): their own rows
        are gone, and MLX marks an array of a failed evaluation as evaluated, so a restore would serve whatever it holds.
        A copy the SSD tier already has was made of the rows from before and stays."""
        with self.lock:
            lost = list(self._unproved)
            # out of the table before they count as proved: the writer thread asks for both under this lock
            for key in lost:
                self._exact_cache.pop(key, None)
            self._unproved.clear()
        if lost:
            self._drop_anchor_keys(lost)
            logger.warning(
                "APC: %d earlier checkpoint(s) dropped, the copy they were to share was not made",
                len(lost),
            )
            fallbacks.record(
                "apc_unwritten_share_dropped", f"{len(lost)} checkpoint(s)"
            )

    def finish_anchor_sharing(self, enforce: bool = True) -> None:
        self._lazy_freed = 0
        self._drop_unproved()
        if enforce:
            self.enforce_anchor_budget()

    def _share_anchor_rows(self, donor_tokens, extra_hash: int = 0, donor_cache=None):
        """Re-point the K/V rows of retained anchors at the checkpoint just stored.

        A request that restored a checkpoint at ``h`` holds, for every position up to ``h``,
        the very rows of that restore, so a retained anchor at or below ``h`` that is a prefix
        of the new checkpoint stores the same bits again. Making it a view of the new
        checkpoint's buffer frees its own copy: a whole chain of anchors costs one buffer.
        Anchors above the restore point were computed by an earlier request and keep their own.
        """
        from mlx_vlm.models.cache import KVCache

        self._last_shared_keys = []
        donor_tokens = tuple(map(int, donor_tokens))
        hit = self._last_hit
        if hit is None or hit[1] != extra_hash or donor_tokens[: len(hit[0])] != hit[0]:
            return 0, [], 0
        limit = len(hit[0])
        views: list = []
        shared = 0
        freed = 0
        with self.lock:
            donor_key = _sequence_hash(donor_tokens, extra_hash, self.block_size)
            if donor_cache is not None:
                donor: Any = SimpleNamespace(
                    prompt_cache=donor_cache, token_ids=donor_tokens
                )
            else:
                donor = self._exact_cache.get(donor_key)
            if donor is None or donor.token_ids != donor_tokens:
                return 0, [], 0
            root = self._kv_share.get(donor_key, (donor_key, 0))[0]
            if root == donor_key:
                self._roots[root] = sum(
                    c.keys.nbytes + c.values.nbytes
                    for c in donor.prompt_cache
                    if type(c) is KVCache
                    and c.keys is not None
                    and c.values is not None
                )
            with self._plock:
                keys = list(self._anchors)
            for key in keys:
                entry = self._exact_cache.get(key)
                n = len(entry.token_ids) if entry is not None else 0
                if (
                    entry is None
                    or entry is donor
                    or n > limit
                    or n >= len(donor_tokens)
                    or entry.extra_hash != extra_hash
                    or not starts_with(donor_tokens, entry.token_ids)
                ):
                    continue
                viewed = 0
                for mine, theirs in zip(
                    entry.prompt_cache, donor.prompt_cache, strict=False
                ):
                    if type(mine) is not KVCache or type(theirs) is not KVCache:
                        continue
                    if mine.keys is None or theirs.keys is None or mine.values is None:
                        continue
                    rows = mine.keys.shape[-2]
                    if (
                        mine.values.shape[-2] != rows
                        or theirs.keys.shape[-2] < rows
                        or theirs.values.shape[-2] < rows
                        or mine.keys.shape[:-2] != theirs.keys.shape[:-2]
                        or mine.keys.dtype != theirs.keys.dtype
                    ):
                        continue
                    self._unproved.add(key)  # until ``anchors_proved``
                    mine.keys = theirs.keys[..., :rows, :]
                    mine.values = theirs.values[..., :rows, :]
                    _carry_mark(mine, theirs)
                    views += [mine.keys, mine.values]
                    viewed += mine.keys.nbytes + mine.values.nbytes
                if viewed:
                    self._kv_share[key] = (root, viewed)
                    freed += viewed
                    self._last_shared_keys.append(key)
                shared += 1
        return shared, views, freed

    # ── provenance ─────────────────────────────────────────────────────
    def last_turn_start(self, token_ids) -> int:
        """Aligned start of the prompt's last assistant turn (its generation prompt), 0 without chat headers.

        The next request re-renders this turn's history, so it shares the prompt only up to here: the state
        saved at this point is the one it restores."""
        arr = ids_array(token_ids)
        if (
            arr is None
            or self.prefill_assistant_header is None
            or not self.turn_start_cuts
        ):
            return 0
        starts = assistant_turn_starts(arr, self.prefill_assistant_header)
        return self.align_prefill_boundary(starts[-1]) if starts else 0

    def semantic_boundaries(self, token_ids):
        arr = ids_array(token_ids)
        if arr is not None:
            with hit_stages.stage("boundaries"):
                boundaries = semantic_boundary_set(
                    arr,
                    self.prefill_assistant_header,
                    self.prefill_message_end,
                    self.prefill_turn_boundary,
                    self.prefill_boundary_tokens,
                    self.turn_start_cuts,
                )
            return {
                self.align_prefill_boundary(n)
                for n in boundaries
                if self.align_prefill_boundary(n) > 0
            }
        return self._semantic_boundaries_loop(token_ids)

    def _semantic_boundaries_loop(self, token_ids):
        boundaries = set()
        header = self.prefill_assistant_header
        assistant = header is None
        previous = None
        turn_end_pending = False
        turn_starts: list[int] = []
        for i, token in enumerate(token_ids):
            if header is not None:
                if self.prefill_turn_boundary:
                    if token == header[0] and turn_end_pending:
                        boundaries.add(
                            i
                        )  # a prior assistant turn ended just before here
                    if token == header[0]:
                        turn_end_pending = False
                    elif token == self.prefill_message_end:
                        turn_end_pending = bool(assistant)
                if token == header[0] or token == self.prefill_message_end:
                    assistant = False
                elif previous == header[0]:
                    assistant = token == header[1]
                    if assistant and self.turn_start_cuts:
                        turn_starts.append(i + 1)
            if assistant and token in self.prefill_boundary_tokens:
                boundaries.add(i + 1)
            previous = token
        n = len(token_ids)
        boundaries.update(b for b in turn_starts if b < n)
        return {
            self.align_prefill_boundary(n)
            for n in boundaries
            if self.align_prefill_boundary(n) > 0
        }

    def _canonical_bounds(self, tokens, extra_hash, maximum, minimum, policy):
        _, stride, final, head, semantic, tail = policy

        def allowed(n):
            if self.aligned_points:
                return self.on_alignment(n) or (n == tail and n > 0)
            return n > 0 and (n in (final, head) or n in semantic or n % stride == 0)

        def previous(n):
            if self.aligned_points:
                return self.align_prefill_boundary(n - 1)
            return max(
                (n - 1) // stride * stride,
                head if head < n else 0,
                final if final < n else 0,
                max((b for b in semantic if b < n), default=0),
            )

        best = 0
        longest_prefix = 0
        with self.lock:
            for entry in self._exact_cache.values():
                n = len(entry.token_ids)
                if not (minimum < n <= maximum):
                    continue
                if entry.extra_hash != extra_hash or not starts_with(
                    tokens, entry.token_ids
                ):
                    continue
                # SPEC-67 defect 3 (prod 12-20 12:37:59): a strict token-prefix entry is an
                # EXACT restore — the enforcement kwargs pin the lookup to this boundary, and
                # the standing slot already resumes in place from arbitrary offsets in
                # production. The canonical grid picks cuttable positions among partial/trim
                # candidates; it must not reject a conversation's tip because the previous
                # turn's cut is not a message/turn boundary of the NEW rendering (a RAM-
                # resident 193856 full-prefix tip lost to an older on-grid SSD entry 184635
                # because allowed(193856) was false).
                if n > longest_prefix:
                    longest_prefix = n
                if n > best and allowed(n):
                    best = n
        if longest_prefix > best:
            best = longest_prefix
        # what the RAM tier alone covers (SPEC-65b Q1): the warm/disk scans below can only
        # extend ``best``, so the RAM loop's result is the RAM-only boundary — the longest
        # strict prefix (grid-independent: that is what RAM can serve exactly)
        ram_best = longest_prefix
        if self.warm is not None:
            limit = maximum
            while limit > max(minimum, best):
                hit = self.warm.find(tokens, extra_hash, limit, max(minimum, best))
                if hit is None:
                    break
                n = hit[1]
                if allowed(n):
                    best = max(best, n)
                    break
                limit = previous(n)
        if self.disk is not None:
            limit = maximum
            while limit > max(minimum, best):
                hit = self.disk.find_exact_prefix(
                    tokens,
                    extra_hash=extra_hash,
                    max_prefix_tokens=limit,
                    min_prefix_tokens=max(minimum, best),
                    block_size=self.block_size,
                )
                if hit is None:
                    break
                n = hit[1]
                # SPEC-67 defect 3: a hit whose match length equals the stored entry's length
                # restores the entry WHOLE (exact) — the grid's cuttable-position rule is for
                # partial/trim candidates and must not reject an off-grid tip (prod 12-20
                # 12:37:47: the 190592 SSD tip was off the new rendering's grid and the lookup
                # served the older on-grid 184635). A trimmed hit (n < stored length) keeps
                # the grid: its resume point is a partial-cut position.
                if allowed(n) or self._exact_entry_length(self.disk, hit[0]) == n:
                    best = max(best, n)
                    break
                limit = previous(n)
        return best, ram_best

    def _exact_entry_length(self, disk, cache_hash) -> int:
        """The stored length of one indexed checkpoint (0 when unknown) — the exactness test
        of an SSD hit (SPEC-67 defect 3)."""
        try:
            path = disk._exact_index.get(cache_hash)
            meta = disk._exact_meta(cache_hash, path) if path is not None else None
            return len(meta[0]) if meta is not None else 0
        except Exception:
            return 0

    def _log_lookup(self, token_ids, chosen: int, stage: str) -> None:
        """One INFO line per long lookup: what the cache held for this prompt and what it chose
        (the idle-resend root cause of the release gate agent.restart_idle check was invisible without it)."""
        if len(token_ids) < 4096 or not logger.isEnabledFor(logging.DEBUG):
            return  # the scan below hashes prefixes: only pay for it when it is read
        tokens = tuple(map(int, token_ids))
        with self.lock:
            held = sorted(
                len(e.token_ids)
                for e in self._exact_cache.values()
                if len(e.token_ids) <= len(tokens) and starts_with(tokens, e.token_ids)
            )
            total = len(self._exact_cache)
        logger.debug(
            "APC lookup: prompt=%d chosen=%d stage=%s prefix_entries=%s of %d resident "
            "anchors=%d rehearsal_guard=%s",
            len(tokens),
            chosen,
            stage,
            held,
            total,
            len(self._anchors),
            self.keep_prior_for is not None,
        )

    def lookup_exact_cache(self, token_ids, *args, **kwargs):
        # Rehearsal discards its live cache at prefill completion. Reserve the
        # finished request's storage for a user request that can return it.
        reuse = _RESTORE_STORAGE.set(tuple(token_ids) != self.keep_prior_for)
        try:
            result = self._lookup_exact_cache(token_ids, *args, **kwargs)
        finally:
            _RESTORE_STORAGE.reset(reuse)
        # the (cache, n) contract; a stubbed _lookup_exact_cache (the _RESTORE_STORAGE wiring
        # test returns a bool) is not subscriptable and gets no diagnosis
        if isinstance(result, tuple) and len(result) == 2:
            served = int(result[1] or 0)
            if served > 0:
                # SPEC-67 B2: a served entry is a live conversation — refresh its activity so
                # the guard's idle bound counts from the last TURN, not the last store (SGLang's
                # lock_ref liveness). Only an exactly-matching resident key refreshes: a
                # trimmed/dense hit serves a shorter boundary than the entry's own key.
                try:
                    key = _sequence_hash(
                        tuple(map(int, token_ids[:served])),
                        self._extra_of(args, kwargs),
                        self.block_size,
                    )
                    self._note_shared(key)
                    if key in self._exact_cache:
                        self._note_fresh_tip(key)
                except Exception:
                    pass  # advisory: a failed refresh just lets the bound age out as before
            if served < len(token_ids):
                # SPEC-66 Stage A: the hit length alone cannot say WHERE consecutive prompts of one
                # conversation diverge (production 12-19 22:00-22:40: tips stored every turn with 0
                # hits, cached_tokens pinned at 121104 while prompts grew to 283K). The miss
                # POSITION goes to one INFO line per prompt; the probe loop above re-asks with
                # descending maxima, so the method memoizes per prompt.
                self._diagnose_prefix_miss(
                    token_ids, self._extra_of(args, kwargs), served
                )
        return result

    def _diagnose_prefix_miss(self, token_ids, extra_hash, hit_len) -> None:
        """One INFO line when the cache holds a same-namespace checkpoint LONGER than this
        lookup's hit but the prompt does not extend it — the re-prefill-every-turn shape.

        vLLM reports ``num_cached_tokens`` and SGLang its radix match length; neither reports the
        miss POSITION (SPEC-66 Stage A prior art). This logs the raw first-mismatch index
        between this prompt and (a) the longest same-namespace stored tip — its tokens are the
        previous turn's prompt — and (b) the longest recent prompt in the ``_recent_prompts``
        deque ``divergence_point`` keeps, with the ids around each mismatch so the position can
        be decoded against the chat template. It also tests the other hypothesis: a token-prefix
        stored under a DIFFERENT namespace (store key vs lookup key disagree for the same
        tokens). Silent in healthy operation: the tip is the hit, or a recent prompt is a pure
        prefix (a healthy extension). Never raises: this is advisory logging off the request's
        critical path."""
        m = len(token_ids)
        # a short prompt is explained at debug level, and only against its own earlier turn
        short = m < 4096
        level = logging.DEBUG if short else logging.INFO
        if hit_len >= m or not logger.isEnabledFor(level):
            return
        tokens = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        # one line per prompt: the coordinator's probe loop re-asks the same prompt
        memo_key = (m, int(tokens[0]), int(tokens[-1]), int(tokens[m // 2]))
        with self._plock:
            memo = self.__dict__.setdefault(
                "_miss_diag_memo", collections.OrderedDict()
            )
            if memo_key in memo:
                return
            memo[memo_key] = True
            while len(memo) > 16:
                memo.popitem(last=False)
            recent = [
                np.asarray(p, dtype=np.int64).reshape(-1)
                for p in list(self.__dict__.get("_recent_prompts") or ())
            ]
        try:
            with self.lock:
                # (length, tokens, key, extra, tier): tokens stay in their stored dtype —
                # the scan probes by index and converts nothing until a candidate survives
                entries = [
                    (len(e.token_ids), e.token_ids, k, e.extra_hash, "ram")
                    for k, e in self._exact_cache.items()
                ]
            disk = self.disk
            if isinstance(disk, SpillDiskStore):
                # the write-behind thread rebinds the dict
                with contextlib.suppress(RuntimeError):
                    entries += [
                        (len(toks), toks, h, extra, "ssd")
                        for h, (toks, extra) in disk._tok_cache().items()
                    ]
            same_ns = [e for e in entries if e[3] == extra_hash and e[0] > hit_len]
            stray = None
            for length, toks, key, extra, tier in entries:
                if extra == extra_hash or not hit_len < length <= m:
                    continue
                # cheap probes first, then the full compare
                if int(toks[length - 1]) != int(tokens[length - 1]) or int(
                    toks[length // 2]
                ) != int(tokens[length // 2]):
                    continue
                if np.array_equal(tokens[:length], np.asarray(toks)):
                    stray = (length, key, extra, tier)
                    break
            # The conversation's own tip is the candidate sharing the LONGEST prefix with this
            # prompt: text-only conversations share one namespace, so "longest same-ns entry"
            # alone would diagnose against another conversation's tip (the repro found every
            # loop comparing against the others' seeds). A candidate whose shared prefix is
            # shorter than the hit is a different conversation (they share only the head): it
            # says nothing about THIS prompt's miss and the line stays silent.
            tip = None
            best_shared = hit_len - 1
            for e in same_ns:
                shared = _first_mismatch(tokens, np.asarray(e[1], dtype=np.int64))
                if shared > best_shared:
                    best_shared = shared
                    tip = e
            prev = None
            for p in recent:
                if len(p) == m and np.array_equal(p, tokens):
                    continue  # the current prompt itself (divergence_point appended it)
                n = _first_mismatch(tokens, p)
                if prev is None or n > prev[0]:
                    prev = (n, p)
            if short and (tip is None or best_shared < len(tip[1]) // 2):
                return  # no stored entry is this conversation's earlier turn
            if (
                tip is None
                and stray is None
                and (prev is None or prev[0] >= len(prev[1]))
            ):
                # healthy: the hit is the longest same-ns entry (no longer tip unmatched) and
                # every recent prompt is a pure prefix of this one (a healthy extension)
                return
            fields: list[str] = [
                f"prompt={m}",
                f"hit={hit_len}",
                f"ns={int(extra_hash)}",
                f"block={int(self.block_size)}",
            ]
            windows: list[str] = []
            anchor_n = None
            if tip is not None:
                tip_len, tip_toks, tip_key, _extra, _tier = tip
                n_tip = _first_mismatch(tokens, tip_toks)
                fields += [
                    f"tip={tip_len}",
                    f"tip_tier={tip[-1]}",
                    f"tip_key={int(tip_key)}",
                    f"tip_mismatch={n_tip}",
                ]
                windows.append(
                    f"tip_ids[{n_tip - 16}:{n_tip + 16}]={_ids_window(tip_toks, n_tip)}"
                )
                anchor_n = n_tip
            if prev is not None:
                n_prev, prev_toks = prev
                fields += [f"prev={len(prev_toks)}", f"prev_mismatch={n_prev}"]
                if anchor_n is None:
                    anchor_n = n_prev
                if tip is None or not np.array_equal(prev_toks, np.asarray(tip[1])):
                    windows.append(
                        f"prev_ids[{n_prev - 16}:{n_prev + 16}]="
                        f"{_ids_window(prev_toks, n_prev)}"
                    )
            if anchor_n is not None:
                windows.insert(
                    0,
                    f"cur_ids[{anchor_n - 16}:{anchor_n + 16}]="
                    f"{_ids_window(tokens, anchor_n)}",
                )
            if stray is not None:
                # one token (comma-separated): the line's fields are space-separated k=v
                fields.append(
                    f"stray=len{stray[0]},key={int(stray[1])},ns={int(stray[2])},"
                    f"tier={stray[3]},lookup_ns={int(extra_hash)}"
                )
            logger.log(
                level,
                "APC miss diagnosis: %s | %s",
                " ".join(fields),
                " ".join(windows),
            )
        except Exception:
            logger.debug("APC miss diagnosis failed", exc_info=True)

    def _prepaid_bytes(self, token_ids, args, kwargs) -> int:
        """Allocated bytes of a finished restore ticket that covers this prompt: the lookup is about to take them over, so its
        memory admission must not count them against the headroom (see ``_PREPAID``)."""
        disk = self.disk
        if not isinstance(disk, SpillDiskStore):
            return 0
        staged = disk.__dict__.get("_staged")
        if not staged:
            return 0
        extra = int(self._extra_of(args, kwargs))
        return sum(
            t.allocated
            for t in list(staged.values())
            if t.done and t.covers(token_ids, extra)
        )

    def _queue_before_adoption(self, key) -> bool:
        """Adoption retires ``key``'s entry, and a write the queue had no room for is only a key in ``_unpersisted``:
        queue it now (the writer takes its own copy of the state), or report that it cannot be queued."""
        disk = self.disk
        if not isinstance(disk, SpillDiskStore):
            return True
        from mlx_vlm.apc import _cache_nbytes

        with self._persist_lock:
            if key not in self._unpersisted:
                return True
            with self.lock:
                entry = self._exact_cache.get(key)
            if entry is None:
                return True
            size = int(_cache_nbytes(entry.prompt_cache))
            with disk.alone_in_queue(int(disk.pending_bytes) + size):
                if not disk.write_now(
                    key, entry.token_ids, entry.extra_hash, entry.prompt_cache
                ):
                    return False
            self._unpersisted.pop(key, None)
            self.persist_queued += 1
        return True

    def _try_adopt_exact_entry(self, token_ids, args, kwargs, n):
        """SPEC-67 B2: ``(cache, key)`` when the locked boundary ``n`` is an exact RAM-resident
        entry the row can alias in place; None otherwise (the caller falls through to the
        clone/restore path).

        The guard is the reservation the clone itself makes (``min_capacity_tokens`` = the
        prompt length): every array cell carrying a capacity dimension (HyV4KVCache/KVCache
        keys) must cover the prompt, or the first append forces the geometric doubling copy
        and the adoption is rejected. The offset is set to the checkpoint length (the standing
        resume's contract); the entry retires — its buffers move to the row, ONE copy for the
        conversation. Mutating the adopted cells is append-only past ``n`` (the HyV4/HyV3
        contract apc_reference documents), so the entry's ``[:n]`` region — what a concurrent
        write-behind writer may still be serializing — is never touched. Advisory: never
        raises; a failed adoption is the unchanged clone path."""
        try:
            if n <= 0:
                return None
            tokens = tuple(map(int, token_ids))
            extra = int(self._extra_of(args, kwargs))
            need = len(tokens)
            with self.lock:
                entry = None
                key = None
                for k, e in self._exact_cache.items():
                    if (
                        len(e.token_ids) == n
                        and int(getattr(e, "extra_hash", 0) or 0) == extra
                        and starts_with(tokens, e.token_ids)
                    ):
                        entry = e
                        key = k
                        break
                if entry is None:
                    return None
                if _BACKGROUND.get() and self._is_fresh_tip(key):
                    return None  # a copy: the conversation's next turn needs the entry
                for c in _kv_cells(entry.prompt_cache):
                    keys = c.keys
                    try:
                        if int(keys.shape[2]) < need:
                            return None  # the clone path reserves capacity; adoption must too
                    except Exception:
                        return None
            if not self._queue_before_adoption(key):
                return None  # the tip's postponed SSD write cannot be queued now: the entry keeps it
            with self.lock:
                if self._exact_cache.get(key) is not entry:
                    return None
                # the row gets its own lists and offsets; a queued write owns its own too (detach_for_writer)
                cache = _owned_cells(entry.prompt_cache, views=False)
                if cache is None:
                    return None
                if self.write_pending(key):
                    _engagement.count("apc_adopted_while_write_pending")
                del self._exact_cache[key]
                # The hit's undo record carries this retired pair, so a later refusal
                # (retract_lookup — the driver's acceptance can refuse an adopted hit) puts
                # it back: an adopted entry must never be lost to a retraction (lead 04:4x).
                self.__dict__["_adopt_retired"] = (key, entry)
                self.adopted_tokens = n  # admission checks this after the lookup: what it did not bill was adopted
            for c in cache:
                if hasattr(c, "offset"):
                    with contextlib.suppress(Exception):
                        c.offset = n
            with self.lock:
                self.stats.exact_hits += 1
                self.stats.hits += 1
                self.stats.matched_tokens += n
            self.observation.event("adoption", key, n, "ram", "adopted_in_place")
            _engagement.count("apc_lookup_adopted")
            logger.info(
                "APC: adopted the resident %d-token checkpoint in place (no clone; the entry retired)",
                n,
            )
            return cache, key
        except Exception:
            logger.debug("adoption failed", exc_info=True)
            return None

    def adoption_state(self) -> tuple:
        """Everything ``adoptable_protected_prefix`` reads besides the prompt: the resident entries, which of them are a fresh
        tip, and the writes pending. Equal states give equal answers, so admission re-probes only when this changes (the probe
        converts and compares the whole prompt: 4 ms at 572K tokens, on every slice of a held job). O(entries)."""
        with self.lock:
            entries = tuple(
                (k, id(e), self._is_fresh_tip(k)) for k, e in self._exact_cache.items()
            )
        disk = self.disk
        flying: tuple = ()
        if isinstance(disk, SpillDiskStore):
            with disk._in_flight_lock:
                flying = tuple(sorted(int(h) for h in disk._in_flight))
        return entries, tuple(self._unpersisted), flying

    def adoptable_protected_prefix(self, token_ids, salts=None):
        """SPEC-67 B2 billing probe: ``(n_tokens, bytes)`` of the guard-protected resident tip
        the lookup will ADOPT in place for this prompt, else ``(0, 0)`` — admission subtracts
        those bytes from the estimate (the request adds only its tail).

        Namespace-blind on purpose: the admission-time caller cannot resolve the driver's row
        salt (apc_salt is derived at row creation), but the GUARDED set is the conversation's
        own — a protected entry is one this process stored within the activity bound, and the
        conversation's next row resolves the same salt (the shape stability that makes the tip
        hit at all). A cross-mode entry sharing the prompt's leading tokens would be adopted by
        the lookup too (same tokens, same ns); the residual divergence (a protected entry whose
        ns differs from the next row's) is flagged by the counter pair
        (memory_admission_adopted vs apc_lookup_adopted). Capacity guard = the adoption's:
        every capacity-bearing cell must cover the prompt. Advisory: total, never raises."""
        if _BACKGROUND.get():
            return 0, 0  # a background row copies a protected tip
        try:
            tokens = tuple(map(int, token_ids))
            need = len(tokens)
            best = (0, 0)
            declined = (
                None  # the verdict record (replay-b2 asked for it: the guard's number)
            )
            seen_protected_prefix = False
            with self.lock:
                for key, e in self._exact_cache.items():
                    m = len(e.token_ids)
                    if m <= best[0] or not starts_with(tokens, e.token_ids):
                        continue
                    if salts is not None and e.extra_hash not in salts:
                        continue  # another tenant's: this row cannot adopt it
                    if not self._is_fresh_tip(key):
                        continue  # only the guarded (conversation-live) tip is predicted
                    if self.write_pending(key):
                        declined = f"protected prefix {m}: its SSD write is pending"
                        continue  # the writer holds the buffers: the row's first append copies them, so bill them
                    seen_protected_prefix = True
                    try:
                        from mlx_vlm.apc import _cache_nbytes

                        size = int(_cache_nbytes(e.prompt_cache))
                    except Exception:
                        size = 0
                    covered = size > 0
                    if not covered:
                        declined = f"protected prefix {m} has no byte size"
                    for cell_index, c in enumerate(_kv_cells(e.prompt_cache)):
                        keys = c.keys
                        try:
                            cap = int(keys.shape[2])
                        except Exception:
                            covered = False
                            declined = f"protected prefix {m}: unreadable capacity"
                            break
                        logger.debug(
                            "APC adoption capacity verdict: cell %d (%s), capacity %d, need %d",
                            cell_index,
                            "head" if getattr(c, "_yunshu_apc_head", False) else "main",
                            cap,
                            need,
                        )
                        if cap < need:
                            covered = False
                            declined = (
                                f"protected prefix {m} capacity {cap} < prompt {need}"
                            )
                            # Tiny shared system prefixes can be inspected before the
                            # conversation tip.  Log long-prefix declines separately so
                            # they cannot hide the capacity verdict for the useful hit.
                            if m >= ADMISSION_DIAG_MIN_TOKENS:
                                logger.info(
                                    "APC adoption capacity decline: cell %d (%s, %s), "
                                    "capacity %d, prefix %d, prompt %d, %d cells",
                                    cell_index,
                                    "head"
                                    if getattr(c, "_yunshu_apc_head", False)
                                    else "main",
                                    type(c).__name__,
                                    cap,
                                    m,
                                    need,
                                    len(e.prompt_cache),
                                )
                            break
                    if covered:
                        best = (m, size)
                        declined = None
            self.__dict__["_adopt_probe"] = {
                "n": best[0],
                "bytes": best[1],
                "declined": declined,
                "seen_protected_prefix": seen_protected_prefix,
            }
            return best
        except Exception:
            self.__dict__["_adopt_probe"] = {
                "n": 0,
                "bytes": 0,
                "declined": "probe failed",
                "seen_protected_prefix": False,
            }
            return (0, 0)

    def _apply_inflight_serve(self, serve_hit, token_ids):
        """Apply DEFECT-4's serve-from-in-flight (the lead's 02:45 scope notes): the hit is the
        in-flight write's payload — ``(n, prompt_cache, cache_hash)`` from the serve registry.

        Shallow copies per entry: the caller adopts the returned cache as the row's working
        cache (the driver sets row.cache = warm[:n]; decode appends to it) while the writer
        still serializes the payload — the writer keeps the originals (detached slices, offset
        fixed at queue time, arrays extracted at write start), the row mutates its copies. The
        array VIEWS are shared: the writer reads [:n] read-only and the row's first append
        regrows its own buffer (the detached slice has no spare capacity), so nothing writes the
        shared arrays in place — the append-only invariant adoption rides, one holder later.
        Stats/observation mirror the adoption path; the tier reads "ram" (memory-resident —
        honest); the served key governs the hit bookkeeping."""
        n, served, key = serve_hit
        cache = [
            own_cache(c) for c in served
        ]  # the registry holds only payloads that can be owned
        with self.lock:
            self.stats.exact_hits += 1
            self.stats.hits += 1
            self.stats.matched_tokens += n
        self.observation.event("inflight_serve", key, n, "ram", "served_from_writer")
        _engagement.count("apc_lookup_served_inflight")
        logger.info(
            "APC: serving %d tokens from the in-flight write the %d-token lookup holds (the file lands behind the hit; no cold prefill)",
            n,
            len(token_ids),
        )
        return cache, n, key

    def _lookup_exact_cache(self, token_ids, *args, **kwargs):
        refresh_retention = kwargs.pop("refresh_retention", True)
        # The checkpoint-plan probe path's candidate boundary (lead 04:4x): when set, a RAM
        # entry at exactly this length with capacity for the prompt is adopted in place. It
        # never reaches upstream's lookup (popped here, like refresh_retention).
        adopt_at = kwargs.pop("adopt_at", None)
        self._expire_boundaries()
        if _MEDIA_COST.get() and self._skip_media_restore(token_ids, args, kwargs):
            self.media_restore_cost.skips += 1
            self.tier_hits["none"] += 1
            self.lookups.append(
                Lookup(len(token_ids), 0, "none", 0.0, time.perf_counter(), None)
            )
            return None, 0
        policy = _CANONICAL_LOOKUP.get()
        ram_grid = None  # the RAM-only boundary of the canonical scan (SPEC-65b Q1's wait scope)
        # DEFECT-4 + the lead's 02:45 scope notes: the in-flight payload this lookup can serve —
        # (n, prompt_cache, cache_hash). serve_now: the serve fires BEFORE the wait (no stall);
        # False: the post-wait abandonment serve (the wait timed out and the lookup served
        # nothing — the defect-4 race fallback).
        serve_hit = None
        serve_now = False
        # The caller's own bounds, read before the canonical branch rewrites them: a serve honours them too (the
        # coordinator's refusal loop lowers the maximum and asks again, and must not be handed the same payload).
        caller_max = kwargs.get("max_prefix_tokens", args[1] if len(args) > 1 else None)
        caller_min = kwargs.get("min_prefix_tokens", args[2] if len(args) > 2 else 0)
        serve_max = len(token_ids) - 1
        if caller_max is not None and caller_max > 0:
            serve_max = min(serve_max, int(caller_max))
        serve_min = int(caller_min or 0) - 1  # the scan wants min_tokens < n
        if policy is not None and policy[0] == id(self):
            names = ("extra_hash", "max_prefix_tokens", "min_prefix_tokens")
            defaults = (0, None, 0)
            vals = [
                kwargs.get(k, args[i] if i < len(args) else d)
                for i, (k, d) in enumerate(zip(names, defaults, strict=True))
            ]
            maximum = len(token_ids) - 1
            if vals[1] is not None and vals[1] > 0:
                maximum = min(maximum, int(vals[1]))
            n, ram_grid = self._canonical_bounds(
                tuple(token_ids), int(vals[0]), maximum, int(vals[2]), policy
            )
            if not n:
                # Scope note 1 (lead 02:45): the canonical long-payload case starts here — a
                # canonical lookup whose boundary locks at zero still has an in-flight payload
                # it can serve (extend from 0 beats the cold return; a longer boundary is
                # still exact, the drift rule keeps its meaning). The registry is empty on
                # every normal lookup: one dict get.
                served0 = None
                if isinstance(self.disk, SpillDiskStore):
                    served0 = self.disk.serveable_prefix_write(
                        token_ids, int(vals[0]), max(0, serve_min), serve_max
                    )
                if served0 is None:
                    self._log_lookup(token_ids, 0, "canonical-none")
                    self.tier_hits["none"] += 1
                    self.lookups.append(
                        Lookup(
                            len(token_ids), 0, "none", 0.0, time.perf_counter(), None
                        )
                    )
                    return None, 0
                serve_hit = served0
                serve_now = True
            # Require this exact boundary, including if eviction races selection.
            # Falling back to a smaller arbitrary guard would reintroduce drift.
            args = ()
            kwargs.update(
                extra_hash=int(vals[0]),
                max_prefix_tokens=n,
                min_prefix_tokens=max(int(vals[2]), n - 1),
            )
        before = self.stats.disk_hits
        t0 = time.perf_counter()
        if self.warm is not None:
            tokens = tuple(map(int, token_ids))
            names = ("extra_hash", "max_prefix_tokens", "min_prefix_tokens")
            defaults = (0, None, 0)
            vals = [
                kwargs.get(k, args[i] if i < len(args) else d)
                for i, (k, d) in enumerate(zip(names, defaults, strict=True))
            ]
            self._promote_warm(tokens, int(vals[0]), vals[1], vals[2])
        stat_fields = ("hits", "exact_hits", "disk_hits", "matched_tokens")
        stats_before = [getattr(self.stats, f, 0) for f in stat_fields]
        skips_before = self.stats.memory_skips
        disk = self.disk
        # A checkpoint the writer is queuing or writing is in memory and nowhere else yet: serving it costs no wait, so
        # neither the prompt's length nor the queue's (the one being written has left it) decides (B-529: an 8K
        # checkpoint evicted 25 ms before its lookup was prefilled cold).
        if serve_hit is None and isinstance(disk, SpillDiskStore) and disk.in_flight():
            # the write wins only over what every tier holds (an SSD file or a cuttable RAM entry may be longer
            # than the newest write once RAM pressure evicted an older checkpoint)
            if policy is not None and policy[0] == id(self):
                floor = n
            elif adopt_at is not None:
                floor = int(adopt_at)
            else:
                floor = self.probe_exact_length(
                    token_ids, self._extra_of(args, kwargs), serve_max, serve_min
                )
            serve_hit = disk.serveable_prefix_write(
                token_ids,
                self._extra_of(args, kwargs),
                max(floor, serve_min),
                serve_max,
            )
            serve_now = serve_hit is not None
        if (
            serve_hit is None
            and not _RAM_ONLY.get()
            and isinstance(disk, SpillDiskStore)
            and len(token_ids) >= HANDOFF_WAIT_MIN_TOKENS
            and (
                disk.handoff_outstanding_bytes() > 0
                # SPEC-66 defect 2 (prod 12-20 12:37:47): the tip's persist is a NORMAL
                # write-behind queue write with no handoff mark, so the outstanding-bytes gate
                # alone let a lookup miss a queued tip and serve an older entry while the
                # prefetch ticket had already built the tip's arrays. The queue length is O(1);
                # the prefix-write scan inside stays bounded by the queue.
                or disk.queued_write_count() > 0
            )
        ):
            # A checkpoint handed to the SSD writer (evicted, or over the RAM budget) is in neither the RAM tier nor the
            # SSD index until its file lands, and its bytes count against the headroom meanwhile. The next turn of the
            # same conversation arrives in under a second (production 12-12 00:43:47: a 490K-token turn 0.6 s after
            # its 488K checkpoint was handed off found only an older one, then skipped even that for memory and
            # prefilled cold). Waiting for the writer costs seconds (shared chunks: only the new ranges are written);
            # a cold prefill of a long prompt costs minutes.
            #
            # SPEC-65b Q1 -- scope the wait to the boundary this lookup can actually use. The boundary the hit needs
            # is ``need`` (the canonical path's n -- kwargs above carry it -- or the exact boundary a caller demands,
            # a decode-tail lookup); what the RAM tier alone covers is ``ram_best``. A wait helps only when some
            # in-flight handoff is longer than what RAM already covers: that file is the covering file for a longer
            # hit (the 12-12 class), and its bytes eat the headroom an SSD restore of ``need`` needs (the other half
            # of the same incident) -- or when it is exactly the demanded boundary. Everything else finishes behind
            # the hit. The old unscoped join stalled the driver thread 2.3-4.0 s on 12-19 23:18/23:48 (333K-365K-token
            # lookups waiting for handoffs the hit could not use; worst on record: a 35.8 s lookup), and the clean
            # after2 probe's case (a) waited 2085 ms for its predecessor's 114688/190464-token files while a 190464
            # RAM hit already existed before the lookup ran.
            names = ("extra_hash", "max_prefix_tokens", "min_prefix_tokens")
            defaults = (0, None, 0)
            vals = [
                kwargs.get(k, args[i] if i < len(args) else d)
                for i, (k, d) in enumerate(zip(names, defaults, strict=True))
            ]
            need = vals[1]
            if ram_grid is not None:
                ram_best = ram_grid
                covered = need is not None and ram_best >= int(need)
            else:
                # a non-canonical lookup: the longest prefix entry RAM holds (no boundary grid applies)
                tokens = tuple(map(int, token_ids))
                with self.lock:
                    lengths = {
                        len(e.token_ids)
                        for e in self._exact_cache.values()
                        if e.extra_hash == int(vals[0])
                        and starts_with(tokens, e.token_ids)
                    }
                ram_best = max(lengths, default=0)
                covered = need is not None and int(need) in lengths
            # Lead 09:5x ruling: a lookup never waits on the MLX thread for an in-flight file
            # LONGER than its own need — that file cannot serve the hit (the restore is bounded
            # by ``need``), and waiting for it only buys restore headroom, which is admission's
            # job (SPEC-67), not a driver-thread stall (post-deploy: 6.6 s and 1.3 s stalls; a
            # 356048-hit waiting an 892224-token write). Wait only for files with n_tokens in
            # (ram_best, need]: the file that can serve a longer hit than RAM. The exact
            # boundary (== need) stays in — the decode-tail class Q1 pins — and an open-ended
            # lookup's need is the prompt's own end.
            eff_need = int(need) if need is not None else len(token_ids) - 1
            handoff_targets = {
                h: v
                for h, v in disk.handoff_marks_beyond(
                    ram_best, None if need is None else int(need)
                ).items()
                if v[1] <= eff_need
            }
            # SPEC-66: the fresh tip's persist write is a NORMAL write-behind write (no handoff
            # mark), so the handoff targets never see it — and the agent client's next request
            # probes before the multi-GiB file lands (flush→probe gap ~0.5-2 s < the write's
            # ~0.7-1.3 s under backlog; and the shared APC budget evicts the tip from RAM within
            # ~1 s while the other conversations churn): every turn fell back to the oldest
            # indexed entry, and each restore of that entry re-birthed it into supersede
            # protection — a self-reinforcing pin (production 12-19 22:32 → 12-20 01:01: three
            # conversations, tips stored every turn with 0 hits, cached_tokens pinned, 33-120 s
            # re-prefills). The queued prefix writes this prompt can still serve join the same
            # ONE bounded wait (lead 08:4x), under the same (ram_best, need] ceiling. RAM
            # covering ``need`` skips the handoff files (the hit serves ``need``; they finish
            # behind it) but NOT the prefix writes: a queued tip is a longer hit than what RAM
            # covers, which is exactly the pin's fix.
            prefix_targets = disk.queued_useful_writes(
                token_ids, int(vals[0]), ram_best, eff_need
            )
            # Scope notes 1+2 (lead 02:45): SERVE BEFORE THE WAIT. An in-flight payload that
            # strictly beats what the lookup can serve now — canonical: the locked boundary
            # (n); non-canonical: what RAM covers (ram_best) — is served immediately and the
            # wait is skipped entirely: the defect-4 shape has no 15 s stall at all. Serving
            # is not waiting: the lead 09:5x scoping (never WAIT for a file longer than the
            # need — waiting only buys headroom, which is admission's job) is untouched, and
            # the canonical long-payload case (a payload above the locked boundary; a longer
            # boundary is still exact) is served too. The wait's own window stays
            # (ram_best, eff_need]; the serve window is (floor, the prompt's own end].
            serve_floor = (
                n if policy is not None and policy[0] == id(self) else ram_best
            )
            if serve_hit is None:
                serve_hit = disk.serveable_prefix_write(
                    token_ids, int(vals[0]), max(serve_floor, serve_min), serve_max
                )
            serve_now = serve_hit is not None
            hands = () if covered else handoff_targets
            if serve_now:
                pass  # the serve branch below applies the hit — the bounded wait never runs
            elif not hands and not prefix_targets:
                if covered:
                    _engagement.count("apc_lookup_wait_ram_covered")
                    logger.debug(
                        "APC: %d-token lookup's boundary %s is RAM-covered; %d handoff byte(s) finish behind it",
                        len(token_ids),
                        need,
                        disk.handoff_outstanding_bytes(),
                    )
                else:
                    _engagement.count("apc_lookup_wait_no_target")
            else:
                waited_ms, still = disk.wait_scoped(hands, prefix_targets)
                logger.info(
                    "APC: waited %.0f ms for %d-token lookup's %d handoff(s) + %d queued "
                    "prefix write(s) beyond %d RAM-covered tokens%s",
                    waited_ms,
                    len(token_ids),
                    len(hands),
                    len(prefix_targets),
                    ram_best,
                    f"; {still} still in flight at the {HANDOFF_WAIT_MAX_S:.0f} s bound"
                    if still
                    else "",
                )
                if still:
                    _engagement.count("apc_lookup_wait_timeout")
                    # DEFECT-4 (prod 12-21 00:17, lead 00:5x): a pending write whose key is a
                    # prefix of the prompt must never be abandoned for a cold prefill — the 15 s
                    # bound left a 23818 MiB write 2.1 s from landing and the 955603-token turn
                    # re-prefilled cold (~6.5 min). Its payload is in memory the whole time (the
                    # writer reads it read-only): capture it here, under the same (ram_best,
                    # eff_need] window the wait used; the serve itself fires below, once the
                    # unchanged lookup has had its say (the indexed path still wins when the
                    # file lands inside the scan).
                    serve_hit = disk.serveable_prefix_write(
                        token_ids,
                        int(vals[0]),
                        max(ram_best, serve_min),
                        min(eff_need, serve_max),
                    )
                # SPEC-66 defect 2, second half (prod 12-20 12:37:47): the canonical boundary
                # locked BEFORE the wait ("Require this exact boundary ... falling back to a
                # smaller arbitrary guard would reintroduce drift"), so a wait that lands the
                # file could not extend the served boundary — the lookup served the older entry
                # while the ticket had just built the tip's arrays. Re-scan the canonical bounds
                # and EXTEND only (n2 > n): a longer boundary is still exact, so the drift rule
                # keeps its meaning. A shorter boundary is never substituted.
                if (
                    waited_ms > 0
                    and not still
                    and policy is not None
                    and policy[0] == id(self)
                ):
                    try:
                        n2, grid2 = self._canonical_bounds(
                            tuple(map(int, token_ids)),
                            int(vals[0]),
                            maximum,
                            int(vals[2]),
                            policy,
                        )
                    except Exception:
                        n2, grid2 = n, ram_grid
                    if n2 > n:
                        logger.info(
                            "APC: the waited-for file landed — canonical boundary extends %d -> %d",
                            n,
                            n2,
                        )
                        _engagement.count("apc_lookup_wait_extended_hit")
                        n = n2
                        ram_grid = grid2
                        args = ()
                        kwargs.update(
                            extra_hash=int(vals[0]),
                            max_prefix_tokens=n,
                            min_prefix_tokens=max(int(vals[2]), n - 1),
                        )
        # SPEC-67 B2 adoption (READY-67 "The takeover's real shape"): when the locked boundary
        # is an exact RAM-resident entry whose cells the row can alias — every capacity-bearing
        # cell covering the prompt, the same reservation the clone makes via
        # min_capacity_tokens — the row takes the entry over in place: the standing slot's
        # no-copy resume, generalized to the conversation's own tip. The entry retires on
        # adoption (its buffers move to the row — the mirror of republish_restore_point's
        # move — so the conversation keeps ONE copy). Any guard failure falls through to the
        # unchanged clone/restore path.
        phases: dict = {}
        adopt_key = None
        cache = None
        if serve_now and serve_hit is not None:
            # DEFECT-4 + the lead's 02:45 scope notes: the hit is the in-flight write's
            # payload, served before any wait — the safety contract lives in the helper.
            cache, n, adopt_key = self._apply_inflight_serve(serve_hit, token_ids)
        elif policy is not None and policy[0] == id(self):
            adopted = self._try_adopt_exact_entry(token_ids, args, kwargs, int(n))
            if adopted is not None:
                cache, adopt_key = adopted
        elif adopt_at is not None:
            # The checkpoint-plan probe path (lead 04:4x): the candidate boundary itself is
            # adopted — the row aliases the RAM-resident entry at exactly that length instead
            # of cloning it. No entry at the boundary (or capacity short) falls through to
            # the unchanged clone/restore path.
            adopted = self._try_adopt_exact_entry(
                token_ids, args, kwargs, int(adopt_at)
            )
            if adopted is not None:
                cache, adopt_key = adopted
                n = int(adopt_at)
        if cache is None:
            if self.disk is not None:
                self.disk.__dict__["last_loaded_key"] = None
            scope_token = _DISK_RESTORE.set([None])
            phase_token = _LOOKUP_PHASES.set(phases)
            prepaid_token = _PREPAID.set(self._prepaid_bytes(token_ids, args, kwargs))
            t_super = time.perf_counter()
            try:
                cache, n = super().lookup_exact_cache(token_ids, *args, **kwargs)
            finally:
                _PREPAID.reset(prepaid_token)
                _LOOKUP_PHASES.reset(phase_token)
                _DISK_RESTORE.reset(scope_token)
        if phases.get("load"):
            total = time.perf_counter() - t_super
            logger.info(
                "APC lookup phases (SSD hit, %d tokens): total %.0f ms = %s, other %.0f ms",
                n,
                total * 1000,
                ", ".join(f"{k} {v * 1000:.0f}" for k, v in phases.items()),
                (total - sum(phases.values())) * 1000,
            )
        if self.stats.memory_skips > skips_before:
            # upstream refuses an SSD restore that cannot make room for twice its bytes and the request then prefills
            # what it skipped (production 12-11 19:29 and 19:36: two 660K-token turns cold, ~400 s each, silently)
            logger.warning(
                "APC: an SSD checkpoint for this %d-token prompt was found but its restore was skipped for memory "
                "(headroom %.1f GiB; %s); %d tokens restored, the rest prefills",
                len(token_ids),
                self._memory_headroom() / (1 << 30),
                self.__dict__.pop("_room_refusal", "no room detail"),
                n,
            )
        if serve_hit is not None and not serve_now and n == 0:
            # DEFECT-4's abandonment fallback: the pre-wait scan missed the payload (its
            # capture raced the scan) and the bounded wait timed out with the lookup serving
            # nothing — serve the pending prefix write from the writer's memory instead of the
            # cold prefill (the primary serve fired before the wait; this one is the race net).
            cache, n, adopt_key = self._apply_inflight_serve(serve_hit, token_ids)
        extra = self._extra_of(args, kwargs)
        self._last_hit = (tuple(map(int, token_ids[:n])), extra) if n else None
        undo = None
        # the hand-over ends with this lookup, hit or not: the slot holds an entry's buffers
        retired = self.__dict__.pop("_adopt_retired", None)
        if self._last_hit is not None:
            deltas = {
                f: getattr(self.stats, f, 0) - b
                for f, b in zip(stat_fields, stats_before, strict=True)
            }
            ekey = hash(self._last_hit)
            with self._plock:
                eprior = list(self._entry_hits.get(ekey) or ()) or None
            undo = {"n": int(n), "deltas": deltas, "ekey": ekey, "eprior": eprior}
            if retired is not None and retired[0] == adopt_key:
                # this hit IS the lookup's adoption: the undo record carries the retired
                # entry, so a refusal (retract_lookup — the driver's acceptance can refuse
                # an adopted hit after the lookup returned) puts it back. An adopted entry
                # must never be lost to a retraction (lead 04:4x).
                undo["adopted"] = retired
            self._note_entry_hit(*self._last_hit)
        if n and refresh_retention:
            self.touch_boundary(token_ids[:n], extra)
        ms = (time.perf_counter() - t0) * 1000.0
        tier = ("ssd" if self.stats.disk_hits > before else "ram") if n else "none"
        if n and self._promoted is not None and self._promoted[0] == n:
            tier = "warm"
        self._promoted = None
        # an adopted entry retired from the cache — its key (captured at adoption) governs the
        # hit bookkeeping, not the LRU's last-access key
        key = adopt_key if adopt_key is not None else self._exact_cache.last_access_key
        if tier == "ssd" and n:
            key = self._note_disk_hit(
                tuple(map(int, token_ids)), int(n), self._extra_of(args, kwargs)
            )
        elif n and key is not None:
            # Runs before this request's begin_request, so this stamps the previous generation: a
            # request that grows past the checkpoint still supersedes it (agent sessions keep one or
            # two checkpoints each on the SSD). A retry of the same prompt is kept by the _last_hit
            # keep-set instead (gate agent.restart_idle 0.1.7: the retry's reply store dropped it).
            with self._plock:
                if key in self._born:
                    self._born[key] = max(self._born[key], self._generation)
        if n and key is not None:
            if undo is not None:
                undo["okey"] = key
                undo["oprior"] = self.observation.hits.get(key)
            self.observation.hit(key)
            if tier == "ssd":
                self.observation.event("promotion", key, n, "ram", "ssd_hit")
        self._log_lookup(token_ids, int(n), f"{tier}")
        self.tier_hits[tier] += 1
        if undo is not None:
            self._hit_undo.append(undo)
        device = getattr(self.disk, "last_device", None) if tier == "ssd" else None
        self.lookups.append(
            Lookup(
                len(token_ids), int(n), tier, round(ms, 1), time.perf_counter(), device
            )
        )
        self._last_lookup_key = (
            (getattr(self.disk, "last_loaded_key", None) if tier == "ssd" else key)
            if n
            else None
        )
        return cache, n

    def accept_lookup(self, cached: int):
        """The row took the newest hit of ``cached`` tokens: its undo record lets go of an adopted entry (the entry's cells
        are the row's buffers, and the record would pin them for up to 64 later hits). Returns that ``(key, entry)`` or None."""
        for undo in reversed(self._hit_undo):
            if undo["n"] == cached:
                return undo.pop("adopted", None)
        return None

    def write_pending(self, key) -> bool:
        """``key``'s SSD write is postponed or in flight: its buffers have a second holder, so adopting it costs a copy."""
        if key in self._unpersisted:
            return True
        disk = self.disk
        if not isinstance(disk, SpillDiskStore):
            return False
        with disk._in_flight_lock:
            return int(key) in disk._in_flight

    def retract_lookup(self, cached: int, *, served: bool = False) -> None:
        """Take back the stats of the newest hit of ``cached`` tokens: the coordinator's
        acceptance checks refused the restore, so it served no request. ``served``: it did, but not a new request
        (a row that starts again), so only the numbers go back."""
        # the refused restore served nothing: the manager-level _last_hit must not still claim it
        # (the refused request's own checkpoint plan reads that slot through _hit_len). Clear it
        # only while it holds a hit of this length — a newer hit of another length belongs to
        # another request's lookup, and that request still owns its own cut.
        last = self.__dict__.get("_last_hit")
        if last is not None and len(last[0]) == int(cached) and not served:
            self._last_hit = None
        newest = next((u for u in reversed(self._hit_undo) if u["n"] == cached), None)
        # a standing-reply hit made no Lookup record: another hit of the same length is not its record
        if newest is None or not newest.get("standing"):
            for rec in reversed(self.lookups):
                if rec.cached == cached and rec.tier != "none":
                    self.lookups.remove(rec)
                    self.tier_hits[rec.tier] -= 1
                    break
        for undo in reversed(self._hit_undo):
            if undo["n"] != cached:
                continue
            self._hit_undo.remove(undo)
            with self.lock:
                for field, delta in undo["deltas"].items():
                    if delta and hasattr(self.stats, field):
                        setattr(self.stats, field, getattr(self.stats, field) - delta)
            with self._plock:
                if undo["ekey"] is None:
                    pass
                elif undo["eprior"] is None:
                    self._entry_hits.pop(undo["ekey"], None)
                else:
                    self._entry_hits[undo["ekey"]] = undo["eprior"]
            okey = undo.get("okey")
            if okey is not None:
                if undo.get("oprior") is None:
                    self.observation.hits.pop(okey, None)
                else:
                    self.observation.hits[okey] = undo["oprior"]
            adopted = undo.get("adopted")
            if adopted is not None and not served:
                # the refused hit was an adoption: the retired entry goes back exactly as it
                # was — the row never touched it (the refusal precedes any handoff), the
                # cells' offset was already its own length, and the stats above are the only
                # thing the refusal takes back. An adopted entry must never be lost to a
                # retraction (lead 04:4x).
                akey, entry = adopted
                with self.lock:
                    self._exact_cache.setdefault(akey, entry)
                self.adopted_tokens = 0  # nothing was adopted: admission bills it again
            return

    def holds_exact(self, token_ids, extra_hash) -> bool:
        """A RAM checkpoint of exactly ``token_ids`` is in the table."""
        key = _sequence_hash(tuple(map(int, token_ids)), extra_hash, self.block_size)
        with self.lock:
            entry = self._exact_cache.get(key)
        return (
            entry is not None
            and entry.extra_hash == extra_hash
            and tuple(entry.token_ids) == tuple(map(int, token_ids))
        )

    def _disk_hit(self, token_ids, extra_hash, maximum=None):
        """``((cache_hash, prefix_len), path)`` of the SSD checkpoint a lookup of ``token_ids`` would restore, from the index
        and headers only; None when RAM or the WARM tier holds an equal or longer prefix or nothing on the SSD matches."""
        disk = self.disk
        if not isinstance(disk, SpillDiskStore):
            return None
        limit = (
            len(token_ids) - 1 if maximum is None else min(len(token_ids) - 1, maximum)
        )
        held = self.probe_exact_length(
            token_ids, extra_hash, limit, 0, include_disk=False
        )
        found = disk.find_exact_prefix(
            tuple(map(int, token_ids)),
            extra_hash=extra_hash,
            max_prefix_tokens=limit,
            min_prefix_tokens=held,
            block_size=self.block_size,
        )
        if found is None:
            return None
        path = disk._shard_path_of(found[0])
        return None if path is None else (found, path)

    def disk_hit_files(self, token_ids, extra_hash, maximum=None) -> list:
        """The files a lookup of ``token_ids`` would read from the SSD tier (the checkpoint file and its shared chunks),
        read from the index and headers only; empty when RAM or the WARM tier holds an equal or longer prefix, or nothing
        on the SSD matches. No restore, no promotion."""
        disk = self.disk
        hit = self._disk_hit(token_ids, extra_hash, maximum)
        if hit is None:
            return []
        path = hit[1]
        files = [path]
        parsed = disk._open_shard_header(path)
        info = apc_chunks.read_info(parsed[1]) if parsed is not None else None
        if info is not None:
            files += [apc_chunks.chunk_path(disk.dir, cid) for cid in info["ids"]]
        return files

    def restore_begin(self, token_ids, extra_hashes, min_bytes: int = 64 << 20):
        """A ``RestoreTicket`` for the big chunked SSD checkpoint a lookup of ``token_ids`` would restore, or None (RAM hit,
        no hit, a small or unchunked file, a lower tier, no room: the plain lookup then does what it always did, including
        its refusals and their stats). Admission is the lookup's own (``_make_room(2 * restore_bytes)`` under the restore
        scope, and the low-RAM check). The caller steps the ticket once per scheduler round and releases it when its job
        ends; the lookup that follows takes the finished arrays over (``SpillDiskStore._take_staged``)."""
        disk = self.disk
        if not isinstance(disk, SpillDiskStore) or disk._chunks is None:
            return None
        hit = None
        for extra in extra_hashes:
            hit = self._disk_hit(token_ids, extra)
            if hit is not None:
                break
        if hit is None:
            return None
        (cache_hash, n), path = hit
        if getattr(disk, "_where", {}).get(cache_hash) is not None:
            return None
        size = int(disk.exact_cache_bytes(cache_hash))
        if size < min_bytes:
            return None
        free = (
            _upstream_apc._free_ram_bytes() if self._disk_min_free_ram_bytes else None
        )
        if free is not None and free < self._disk_min_free_ram_bytes:
            return None
        scope = _DISK_RESTORE.set([None])
        try:
            if not self._make_room(2 * size):
                return None
        finally:
            _DISK_RESTORE.reset(scope)
        # At the capacity the plain disk load uses (the stored rows, no padding): the validator and the cache build read the
        # row count as the offset, and the reserve pad runs after them. A ticket padded to the prompt's capacity made Qwen4's
        # validator drop the checkpoint (beside-decode5: "offset 194560, rows 194560, tokens 192512") and the request went cold.
        ticket = disk.restore_begin(path, token_ids[:n], extra)
        if ticket is not None:
            _engagement.count("apc_restore_ticket")
        return ticket

    def prefetch_ready(
        self,
        token_ids,
        extra_hashes,
        min_bytes: int = 64 << 20,
        memo: dict | None = None,
    ) -> bool:
        """False while the SSD files this prompt's lookup would read are still being read into memory by the prefetch
        thread (``apc_prefetch``); True when there is nothing to wait for (RAM hit, no hit, small files, or read). The
        MLX thread then restores from memory instead of blocking every decoding row on the disk.

        ``memo`` (one dict per waiting job) keeps the files found on the first call: a waiting job asks again before
        every decode step, and finding them converts and searches the whole prompt each time."""
        from . import apc_prefetch

        if memo is not None and "files" in memo:
            prefetcher = self.__dict__.get("_prefetcher")
            if memo.get("bypass"):
                return True
            return prefetcher is None or prefetcher.ready(
                memo["files"], owner=memo, compute_s=memo["compute_s"]
            )
        files: list = []
        for extra in extra_hashes:
            files = self.disk_hit_files(token_ids, extra)
            if files:
                break
        if not files:
            logger.info(
                "APC prefetch: no SSD files for a %d-token prompt (RAM hit, no hit, or salts %s unmatched)",
                len(token_ids),
                list(extra_hashes),
            )
            return True
        try:
            size = sum(f.stat().st_size for f in files)
        except OSError:
            return True
        if size < min_bytes:
            return True
        if memo is not None:
            memo["files"] = files
            # Charge only the tokens SSD adds to the RAM/WARM hit, never the whole prompt.
            maximum = len(token_ids) - 1
            ram = self.probe_exact_length(
                token_ids, extra, maximum, 0, include_disk=False
            )
            hit = self._disk_hit(token_ids, extra)
            gained = max(0, hit[0][1] - ram) if hit is not None else 0
            # Same cautious 1,500 tokens/s prior as TieredDiskStore's cost
            # model, until this model has an observed foreground prefill speed.
            tps = self.disk.prefill_tps or DEFAULT_PREFILL_TPS
            memo["compute_s"] = gained / tps
        prefetcher = self.__dict__.get("_prefetcher")
        if prefetcher is None:
            prefetcher = self.__dict__["_prefetcher"] = apc_prefetch.DiskPrefetcher(
                self.disk.discard_damaged
            )
        return prefetcher.ready(
            files, owner=memo, compute_s=memo["compute_s"] if memo is not None else None
        )

    def probe_exact_snapshot(self, token_ids, extra_hash, maximum) -> ExactProbe:
        """One pass over the RAM tier for one prompt (SPEC-130), so a caller that asks again with a
        smaller maximum walks the answer instead of comparing the prompt with every entry again.

        An entry that matches from its first token is a length; one that diverges has a longest common
        prefix that is not, so it goes to ``ExactProbe.rest`` and is still compared — those few, not the
        whole tier. Entries are changed by the writer thread and dropped by eviction under
        ``self.lock``, so the pass records what it saw and ``probe_exact_length`` checks it is still
        what it saw before trusting it; a stale pass costs one scan, never a wrong number."""
        if type(token_ids) in (list, tuple) and token_ids and type(token_ids[0]) is int:
            tokens = tuple(token_ids)
        else:
            tokens = tuple(map(int, token_ids))
        maximum = min(len(tokens) - 1, int(maximum))
        lengths: list[tuple[int, int, bool]] = []
        rest: list[Any] = []
        seen: list[tuple[int, Any]] = []
        with self.lock:
            count = len(self._exact_cache)
            for key, e in self._exact_cache.items():
                seen.append((key, e))
                if e.extra_hash != extra_hash:
                    continue
                if (
                    len(e.token_ids) <= maximum
                    and tokens[: len(e.token_ids)] == e.token_ids
                ):
                    lengths.append(
                        (
                            len(e.token_ids),
                            key,
                            _upstream_apc._dense_checkpoint_trimmable(
                                e.prompt_cache, len(e.token_ids)
                            ),
                        )
                    )
                else:
                    rest.append(e)
            lengths.sort(reverse=True)
            return ExactProbe(count, tuple(seen), tuple(lengths), tuple(rest))

    def probe_exact_length(
        self,
        token_ids,
        extra_hash,
        maximum,
        minimum,
        include_disk=True,
        snapshot: ExactProbe | None = None,
    ) -> int:
        """Length the next lookup_exact_cache would restore (HOT / WARM / SSD index), read from
        metadata only: no restore, no promotion. 0 when nothing qualifies.

        ``snapshot`` (``probe_exact_snapshot``) replaces the RAM scan with the list it took: the same
        numbers, when the tier has not moved since. WARM and SSD keep their own search either way."""
        if type(token_ids) in (list, tuple) and token_ids and type(token_ids[0]) is int:
            tokens = tuple(token_ids)  # a long prompt: no per-id conversion
        else:
            tokens = tuple(map(int, token_ids))
        maximum = min(len(tokens) - 1, int(maximum))
        if maximum <= minimum:
            return 0
        best = 0
        with self.lock:
            if snapshot is not None and snapshot.still_current(self._exact_cache):
                under = 0
                cuttable_above = False
                for n, _key, cuttable in snapshot.lengths:  # longest first
                    if n <= maximum:
                        under = n
                        break
                    cuttable_above = cuttable_above or cuttable
                # an entry longer than the question cannot be compared from its first token, so it
                # answers with the question's own block-aligned length when its K/V is cuttable
                if cuttable_above:
                    under = max(under, maximum // self.block_size * self.block_size)
                for e in (
                    snapshot.rest
                ):  # the ones that diverged: compared, as the scan would
                    n = _upstream_apc._checkpoint_match_len(
                        tokens,
                        e.token_ids,
                        maximum,
                        self.block_size,
                        _upstream_apc._dense_checkpoint_trimmable(
                            e.prompt_cache, len(e.token_ids)
                        ),
                    )
                    if n > max(minimum, under):
                        under = n
                if under > minimum:
                    best = under
            else:
                for e in self._exact_cache.values():
                    if e.extra_hash != extra_hash:
                        continue
                    n = _upstream_apc._checkpoint_match_len(
                        tokens,
                        e.token_ids,
                        maximum,
                        self.block_size,
                        _upstream_apc._dense_checkpoint_trimmable(
                            e.prompt_cache, len(e.token_ids)
                        ),
                    )
                    if n > max(minimum, best):
                        best = n
        if self.warm is not None:
            found = self.warm.find(tokens, extra_hash, maximum, max(minimum, best))
            if found is not None:
                best = found[1]
        if self.disk is not None and include_disk:
            found = self.disk.find_exact_prefix(
                tokens,
                extra_hash=extra_hash,
                max_prefix_tokens=maximum,
                min_prefix_tokens=max(minimum, best),
                block_size=self.block_size,
            )
            if found is not None:
                best = found[1]
        return best

    def admission_diagnostic(self, token_ids, *, mem_est=0, detail=""):
        """SPEC-67 Stage A: one advisory line for a long request the memory gate is HOLDING —
        where the prompt's longest boundary actually lives, the bytes each tier holds, and why
        the RAM tier gave the billing no discount.

        The production shape (12-20 serve_log + yunshu.log): 317/960 requests queued >3 s and
        252 of them with a >99% hit — admission billed a 99.9% hit exactly like a cold prompt
        while the previous turn's tip sat in memory as
        write-behind payload ("pending 22693 MiB"), and the request then read the same KV back
        from SSD ("write -> free -> read back -> bill twice"). This logs the three boundaries any
        billing fix has to reason about: (a) the RAM tier — longest strict prefix and why the
        discount missed (the shared-prefix flag off; the tip not resident: evicted by whom / no
        store event / over the RAM budget; the fresh-tip guard's state), (b) the in-flight
        write-behind payload — handoff marks (65b's, n_tokens-scoped) plus the queued prefix
        writes (SPEC-66: the tip's persist is a NORMAL queue write, no handoff mark), with the
        bytes each holds, (c) the SSD index — longest prefix boundary, files, bytes.

        The scans are NAMESPACE-BLIND: the salt is derived per row by the driver at row creation
        (``apc_salt`` folds the drafting/ngram decision and the driver's arithmetic identity), so
        an admission-time caller cannot resolve it without duplicating driver logic — and the
        token prefix is the conversation's identity anyway (every text-only conversation shares
        one salt; SPEC-66 read the production namespace as shared across conversations). Each
        scan reports the namespaces its boundary entries actually carry. Advisory: never raises,
        never blocks or changes admission; the scans are read-only over bounded structures (the
        RAM grid, the 512-event observation tail, the index, the writer queue) and run once per
        held long turn, off the MLX thread."""
        result: dict = {}
        try:
            n_prompt = len(token_ids)
            if n_prompt < ADMISSION_DIAG_MIN_TOKENS:
                return result
            tokens = tuple(map(int, token_ids))
            prompt_arr = np.asarray(tokens, dtype=np.int64).reshape(-1)

            def _prefix_of(m, ids):
                """Strict-prefix test with the cheap probes first."""
                if not (0 < m < n_prompt):
                    return False
                if (
                    int(ids[m - 1]) != tokens[m - 1]
                    or int(ids[m // 2]) != tokens[m // 2]
                ):
                    return False
                return np.array_equal(
                    prompt_arr[:m], np.asarray(ids[:m], dtype=np.int64).reshape(-1)
                )

            # (a) RAM: the longest strict prefix, its bytes, the shareable part the billing
            # discount would have taken (only meaningful with the flag on), and the namespaces
            # the prefix entries carry.
            ram_best = 0
            ram_key = None
            ram_bytes = 0
            ram_ns = set()
            with self.lock:
                for key, e in self._exact_cache.items():
                    ids = e.token_ids
                    m = len(ids)
                    if m >= n_prompt or m <= ram_best:
                        continue
                    if (
                        int(ids[m - 1]) != tokens[m - 1]
                        or int(ids[m // 2]) != tokens[m // 2]
                    ):
                        continue
                    if tuple(ids) != tokens[:m]:
                        continue
                    ram_best = m
                    ram_key = key
                    with contextlib.suppress(TypeError, ValueError):
                        ram_ns.add(int(getattr(e, "extra_hash", 0) or 0))
                    try:
                        from mlx_vlm.apc import _cache_nbytes

                        ram_bytes = int(_cache_nbytes(e.prompt_cache))
                    except Exception:
                        ram_bytes = 0

            disk = self.disk
            has_disk = isinstance(disk, SpillDiskStore)

            # (c) SSD: the indexed prefix boundaries — namespace-blind (exact_prefixes_of
            # filters by ns the admission-time caller cannot resolve); their longest is the
            # conversation's tip, the yardstick for the residency questions below.
            ssd_best = 0
            ssd_files = 0
            ssd_bytes = 0
            ssd_tip_bytes = 0
            ssd_ns = set()
            if has_disk:
                try:
                    with disk._index_lock:
                        items = list(disk._exact_index.items())
                except Exception:
                    items = []
                for h, path in items:
                    try:
                        meta = disk._exact_meta(h, path) if path is not None else None
                        if meta is None:
                            continue
                        stored, sextra, _trimmable = meta
                        m = len(stored)
                        if not _prefix_of(m, stored):
                            continue
                        ssd_files += 1
                        with contextlib.suppress(TypeError, ValueError):
                            ssd_ns.add(int(sextra or 0))
                        size = 0
                        with contextlib.suppress(OSError):
                            size = int(os.path.getsize(path))
                        ssd_bytes += size
                        if m > ssd_best:
                            ssd_best = m
                            ssd_tip_bytes = size
                    except Exception:
                        continue

            # (b) in-flight: handoff marks (length-scoped; prefix-verified through the index when
            # the file is known yet) + the queued prefix writes (namespace-blind, with sizes).
            handoff_marks = 0
            handoff_best = 0
            handoff_bytes = 0
            handoff_verified = 0
            handoff_tip_bytes = 0
            queued_count = 0
            queued_best = 0
            queued_bytes = 0
            queued_ns = set()
            if has_disk:
                try:
                    marks = disk.handoff_marks_beyond(0)
                except Exception:
                    marks = {}
                handoff_marks = len(marks)
                for h, mark in marks.items():
                    try:
                        size, m = int(mark[0]), int(mark[1])
                    except (TypeError, ValueError, IndexError):
                        continue
                    handoff_bytes += size
                    if m > n_prompt:
                        continue
                    if m > handoff_best:
                        handoff_best = m
                        handoff_tip_bytes = size
                    verified = None
                    try:
                        path = disk._exact_index.get(h)
                        meta = disk._exact_meta(h, path) if path is not None else None
                        if meta is not None:
                            verified = _prefix_of(m, meta[0])
                    except Exception:
                        verified = None
                    if verified:
                        handoff_verified += 1
                try:
                    qitems = list(disk._q.queue)
                except Exception:
                    qitems = []
                for item in qitems:
                    try:
                        _shard_id, _hashes, payload, _ev, _size = item
                    except (ValueError, TypeError):
                        continue
                    toks = getattr(payload, "token_ids", None)
                    if toks is None:
                        continue  # a layer-major payload: not an exact-cache checkpoint
                    try:
                        n = len(toks)
                        with contextlib.suppress(TypeError, ValueError):
                            queued_ns.add(int(getattr(payload, "extra_hash", 0) or 0))
                        if not _prefix_of(n, toks):
                            continue
                        size = int(_size)
                    except (TypeError, ValueError):
                        continue
                    queued_count += 1
                    queued_bytes += size
                    if n > queued_best:
                        queued_best = n

            expected_tip = max(ssd_best, handoff_best, queued_best, ram_best)

            # Why the RAM tier missed: the discount path's own gate first, then the residency
            # story from the observation tail (the last 512 lifecycle events), then the budget.
            reasons = []
            evict_age = None
            evict_reason = None
            store_age = None
            events = []
            try:
                events = list(self.observation.events)
            except Exception:
                events = []
            if expected_tip and ram_best < expected_tip:
                tol = max(64, expected_tip // 100)
                for ev in reversed(events):
                    try:
                        t_tokens = int(ev.get("tokens") or 0)
                    except (TypeError, ValueError):
                        continue
                    if abs(t_tokens - expected_tip) > tol:
                        continue
                    action = ev.get("action")
                    try:
                        age = time.time() - float(ev.get("t") or 0)
                    except (TypeError, ValueError):
                        age = -1.0
                    if action == "eviction" and evict_age is None:
                        evict_reason = str(ev.get("reason") or "?")
                        evict_age = age
                    elif action == "admission" and store_age is None:
                        store_age = age
                    if evict_age is not None and store_age is not None:
                        break
                if evict_reason is not None:
                    reasons.append(
                        f"tip not resident: evicted by {evict_reason} {evict_age:.0f}s ago"
                    )
                elif store_age is not None:
                    reasons.append(
                        f"tip stored {store_age:.0f}s ago, not resident now "
                        f"(no eviction in the last {len(events)} events)"
                    )
                else:
                    reasons.append(
                        f"no store/eviction event for ~{expected_tip} tokens "
                        f"in the last {len(events)} events"
                    )
            tip_bytes = handoff_tip_bytes or ssd_tip_bytes or ram_bytes
            budget = float(getattr(self, "memory_max_bytes", 0) or 0)
            over_budget = bool(budget > 0 and tip_bytes > 0 and tip_bytes > budget)
            if over_budget:
                reasons.append(
                    f"tip ~{tip_bytes / (1 << 30):.1f} GiB exceeds the "
                    f"{budget / (1 << 30):.0f} GiB RAM budget"
                )
            if ram_key is not None:
                try:
                    protected = bool(self._is_fresh_tip(ram_key))
                except Exception:
                    protected = False
                reasons.append(f"ram entry fresh-tip-protected={protected}")

            def _ns(values):
                return ", ".join(str(v) for v in sorted(values)) if values else "none"

            probe = self.__dict__.get("_adopt_probe") or {}
            probe_txt = (
                f"billing probe: adopted-prefix {probe['n']} "
                f"({probe['bytes'] / (1 << 30):.2f} GiB)"
                if probe.get("n")
                else "billing probe: none ("
                + str(
                    probe.get("declined")
                    or (
                        "no protected prefix entry"
                        if not probe.get("seen_protected_prefix")
                        else "unknown"
                    )
                )
                + ")"
            )
            logger.info(
                "APC admission diagnostic (held): %d-token prompt, estimate %.2f GiB after "
                "discounts%s | RAM longest %d (%.2f GiB, ns %s) "
                "[%s] | in-flight: %d handoff mark(s) longest %d (%.0f MiB pending, %d "
                "prefix-verified) + %d queued prefix write(s) up to %d (%.0f MiB, ns %s) | SSD "
                "indexed longest %d (%d files, %.2f GiB, ns %s) | expected tip %d | %s",
                n_prompt,
                mem_est / (1 << 30),
                f"; {detail}" if detail else "",
                ram_best,
                ram_bytes / (1 << 30),
                _ns(ram_ns),
                "; ".join(reasons) if reasons else "resident",
                handoff_marks,
                handoff_best,
                handoff_bytes / (1 << 20),
                handoff_verified,
                queued_count,
                queued_best,
                queued_bytes / (1 << 20),
                _ns(queued_ns),
                ssd_best,
                ssd_files,
                ssd_bytes / (1 << 30),
                _ns(ssd_ns),
                expected_tip,
                probe_txt,
            )
            _engagement.count("apc_admission_diagnostic")
            result = {
                "prompt_tokens": n_prompt,
                "ram_longest": ram_best,
                "ram_bytes": ram_bytes,
                "ram_ns": sorted(ram_ns),
                "handoff_marks": handoff_marks,
                "handoff_longest": handoff_best,
                "handoff_bytes": handoff_bytes,
                "queued_writes": queued_count,
                "queued_longest": queued_best,
                "queued_bytes": queued_bytes,
                "queued_ns": sorted(queued_ns),
                "ssd_longest": ssd_best,
                "ssd_files": ssd_files,
                "ssd_bytes": ssd_bytes,
                "ssd_ns": sorted(ssd_ns),
                "expected_tip": expected_tip,
                "over_ram_budget": over_budget,
                "reasons": reasons,
            }
        except Exception:
            logger.debug("admission diagnostic failed", exc_info=True)
        return result

    def _skip_media_restore(self, token_ids, args, kwargs):
        """Inspect HOT metadata before upstream allocates/copies the restore.

        Explicit checkpoint policies do not set _MEDIA_COST. Use upstream's
        matching rule: dense entries can restore a shorter shared block prefix.
        """
        from mlx_vlm.apc import _cache_nbytes

        tokens = tuple(map(int, token_ids))
        extra = self._extra_of(args, kwargs)
        maximum = kwargs.get("max_prefix_tokens", args[1] if len(args) > 1 else None)
        minimum = kwargs.get("min_prefix_tokens", args[2] if len(args) > 2 else 0)
        maximum = min(len(tokens) - 1, maximum or len(tokens) - 1)
        with self.lock:
            candidates = []
            for e in self._exact_cache.values():
                if e.extra_hash != extra:
                    continue
                n = _upstream_apc._checkpoint_match_len(
                    tokens,
                    e.token_ids,
                    maximum,
                    self.block_size,
                    _upstream_apc._dense_checkpoint_trimmable(
                        e.prompt_cache, len(e.token_ids)
                    ),
                )
                if n > minimum:
                    candidates.append((n, e))
            best = max(candidates, key=lambda pair: pair[0], default=None)
            if best is None:
                return False
            n, entry = best
            size = _cache_nbytes(entry.prompt_cache)
        return not self.media_restore_cost.worth(size, n, len(tokens) - n)

    @staticmethod
    def _extra_of(args, kwargs) -> int:
        return int(kwargs.get("extra_hash", args[0] if args else 0) or 0)

    def lookup_prefix(self, token_ids, *args, **kwargs):
        """Block-mode (plain KV) families: the in-RAM block pool."""
        t0 = time.perf_counter()
        matched, n = super().lookup_prefix(token_ids, *args, **kwargs)
        for block in matched:
            self.observation.hit(block.block_hash)
        ms = (time.perf_counter() - t0) * 1000.0
        self.lookups.append(
            Lookup(
                len(token_ids),
                int(n),
                "ram" if n else "none",
                round(ms, 1),
                time.perf_counter(),
            )
        )
        return matched, n

    def lookup_prefix_disk_cache(self, token_ids, *args, **kwargs):
        t0 = time.perf_counter()
        cache, n = super().lookup_prefix_disk_cache(token_ids, *args, **kwargs)
        ms = (time.perf_counter() - t0) * 1000.0
        if n:
            self.lookups.append(
                Lookup(len(token_ids), int(n), "ssd", round(ms, 1), time.perf_counter())
            )
        return cache, n

    def take_lookup(
        self, prompt_len: int, cached: int, since: float = 0.0
    ) -> Lookup | None:
        """The most recent lookup (after ``since``, a perf_counter time) of a prompt this
        long that found ``cached`` tokens."""
        for rec in reversed(self.lookups):
            if rec.t < since:
                break
            if rec.prompt_len == prompt_len and rec.cached == cached:
                return rec
        return None

    # ── cache browser (accounting only) ────────────────────────────────
    def _note_entry_hit(self, tokens: tuple, extra: int) -> None:
        key = hash((tokens, extra))
        with self._plock:
            rec = self._entry_hits.pop(key, None) or [0, 0.0]
            rec[0] += 1
            rec[1] = time.monotonic()
            self._entry_hits[key] = rec
            while len(self._entry_hits) > ENTRY_HITS_MAX:
                self._entry_hits.popitem(last=False)

    def cache_overview(self, max_entries: int = 200) -> dict:
        """Tiers, lookup counters and capped entry metadata for the console.

        Entries carry a short hash label, never token ids or text. The lock is held only
        while the RAM entries are listed (metadata reads, no tensor copies).
        """
        from mlx_vlm.apc import _cache_nbytes

        now = time.monotonic()
        max_entries = max(0, int(max_entries))
        with self._plock:
            hits = {k: tuple(v) for k, v in self._entry_hits.items()}

        def meta(tokens, extra, tier, nbytes, rank):
            key = hash((tuple(tokens), extra))
            h = hits.get(key)
            return {
                "key": format(key & 0xFFFFFFFF, "08x"),
                "tokens": len(tokens),
                "bytes": nbytes,
                "tier": tier,
                "lru_rank": rank,
                "hits": h[0] if h else 0,
                "last_hit_age_s": round(now - h[1], 1) if h else None,
            }

        entries: list[dict] = []
        with self.lock:
            ram_items = list(self._exact_cache.values())
            ram_bytes = self._resident_bytes_locked()
            n_ram = len(ram_items)
            newest = ram_items[-max_entries:] if max_entries else []
            cap_ram = int(self.memory_max_bytes or 0)
        # per-entry work (token-tuple hash, shape-only byte count) runs outside the lock
        for i, e in enumerate(reversed(newest)):
            entries.append(
                meta(
                    e.token_ids,
                    e.extra_hash,
                    "ram",
                    _cache_nbytes(e.prompt_cache),
                    i,
                )
            )
        tiers = [
            {
                "name": "ram",
                "used_bytes": ram_bytes,
                "cap_bytes": cap_ram,
                "entries": n_ram,
                "hits": self.tier_hits.get("ram", 0),
            }
        ]
        warm = self.warm
        n_warm = 0
        if warm is not None:
            w_items = list(warm.entries.values())
            n_warm = len(w_items)
            tiers.append(
                {
                    "name": "warm",
                    "used_bytes": int(warm.bytes),
                    "cap_bytes": int(warm.budget_bytes),
                    "entries": n_warm,
                    "hits": self.tier_hits.get("warm", 0),
                    "mode": warm.mode,
                }
            )
            room = max(0, max_entries - len(entries))
            for i, e in enumerate(reversed(w_items[-room:] if room else [])):
                entries.append(
                    meta(e.token_ids, e.extra_hash, "warm", int(e.nbytes), i)
                )
        disk = self.disk
        if isinstance(disk, SpillDiskStore):
            try:
                rows = _disk_tiers(disk)
            except Exception:  # noqa: BLE001 - a broken store must not hide RAM
                rows = []
            for i, t in enumerate(rows):
                tiers.append(
                    {
                        "name": "ssd" if i == 0 else f"ssd{i + 1}",
                        "used_bytes": int(t.get("used_bytes") or 0),
                        "cap_bytes": int(t.get("cap_bytes") or 0),
                        "entries": int(t.get("entries") or 0),
                        "hits": self.tier_hits.get("ssd", 0)
                        if i == 0
                        else t.get("hits"),
                        "hit_bytes": int(t.get("hit_bytes") or 0),
                        "read_bps": t.get("read_bps"),
                        "effective_read_bps": t.get("effective_read_bps"),
                        "cost_rejected": int(t.get("cost_rejected") or 0),
                        "path": t.get("path"),
                    }
                )
        hit = sum(v for k, v in self.tier_hits.items() if k != "none")
        return {
            "tiers": tiers,
            "lookups": {
                "hit": hit,
                "miss": int(self.tier_hits.get("none", 0)),
                "by_tier": {k: v for k, v in self.tier_hits.items() if k != "none"},
            },
            "entries": entries,
            "entries_truncated": n_ram + n_warm > len(entries),
        }

    def invalidate_exact(self, keys):
        """Forget a quarantined row's publications and restore source, without spill."""
        keys = set(keys)
        with self.lock:
            for key in keys:
                self._exact_cache.pop(key, None)
                self._unpersisted.pop(key, None)
        if self.warm is not None:
            self.warm.invalidate_exact(keys)
        with self._plock:
            for key in keys:
                for name in (
                    "_born",
                    "_anchors",
                    "_anchor_sig",
                    "_kv_share",
                    "_retention",
                    "_tail_keys",
                    "_restore_births",
                ):
                    self.__dict__.get(name, {}).pop(key, None)
                self._head_keys.discard(key)
        self._hit_undo = collections.deque(
            (
                u
                for u in self._hit_undo
                if u.get("okey") not in keys
                and (u.get("adopted") or (None,))[0] not in keys
            ),
            maxlen=64,
        )
        for name in ("_standing", "_last_hit"):
            held = self.__dict__.get(name)
            if held is not None:
                salt = held[2] if name == "_standing" else held[1]
                if _sequence_hash(held[0], salt, self.block_size) in keys:
                    if name == "_last_hit":
                        self._last_hit = None
                    else:
                        self.__dict__.pop(name, None)
        tail_lengths = self.__dict__.get("_decode_tail_lengths", {})
        for salt, tails in tail_lengths.items():
            tail_lengths[salt] = [t for t in tails if t[2] not in keys]
        if isinstance(self.disk, SpillDiskStore):
            self.disk.invalidate_exact(keys)
        self._note_shared()
        _engagement.count("apc_quarantine")

    def clear_tier(self, tier: str) -> dict:
        """Drop every entry of one tier (``ram`` / ``warm`` / ``ssd``); returns bytes freed.

        Counters survive. RAM entries are dropped, not demoted to a lower tier.
        """
        if tier == "ram":
            with self.lock:
                freed = self._resident_bytes_locked()
                n = len(self._exact_cache)
                stats: Any = getattr(self, "stats")  # noqa: B009 - untyped upstream attribute
                super().clear()  # block pool + exact cache; it resets stats, restored below
                self.stats = stats
                collections.OrderedDict.clear(self._exact_cache)
            self._note_shared()
            self._forget_adoptions()
            # never nest the two locks: other paths take them in the opposite order
            with self._plock:
                self._head_keys.clear()
                self._retention.clear()
                self._anchors.clear()
                self._anchor_sig.clear()
                self._kv_share.clear()
                self._roots.clear()
                self._head_prefixes.clear()
                self._entry_hits.clear()
                self._nbytes_memo.clear()
            for name in ("_decode_tail_lengths", "_tail_keys", "_standing"):
                self.__dict__.pop(
                    name, None
                )  # reply-cache memory of entries that are gone
            self._span_plans.clear()
            return {"tier": "ram", "entries": n, "freed_bytes": int(freed)}
        if tier == "warm":
            warm = self.warm
            if warm is None:
                return {"tier": "warm", "entries": 0, "freed_bytes": 0}
            with warm._lock:
                for i in warm._inflight.values():
                    i.cancelled = True
                warm._inflight.clear()
            n, freed = len(warm.entries), int(warm.bytes)
            warm.entries.clear()
            warm.bytes = 0
            return {"tier": "warm", "entries": n, "freed_bytes": freed}
        if tier == "ssd":
            disk = self.disk
            if not isinstance(disk, SpillDiskStore):
                return {"tier": "ssd", "entries": 0, "freed_bytes": 0}
            # a checkpoint already handed to the writer is in neither index nor RAM: stop the postponed ones and
            # let the queued ones land first, so the sweep below sees (and drops) every file this clear covers
            self._unpersisted.clear()
            disk.flush()
            before = sum(int(t.get("used_bytes") or 0) for t in _disk_tiers(disk))
            keys = _disk_keys(disk)
            n = sum(1 for k in keys if disk.drop_exact(k))
            after = sum(int(t.get("used_bytes") or 0) for t in _disk_tiers(disk))
            return {
                "tier": "ssd",
                "entries": n,
                "freed_bytes": max(0, before - after),
                "busy": len(keys) - n,
            }
        raise ValueError(f"unknown cache tier {tier!r}")

    def clear(self) -> None:
        if self.warm is not None:
            self.warm.clear()
        super().clear()
        self._nbytes_memo.clear()
        self._anchors.clear()
        self._anchor_sig.clear()
        self._kv_share.clear()
        self._roots.clear()
        self._last_hit = None
        self._last_shared_keys.clear()
        self._console_requests.clear()
        self._unpersisted.clear()  # no postponed write of an entry that is gone
        self._span_plans.clear()
        for name in ("_decode_tail_lengths", "_tail_keys", "_standing"):
            self.__dict__.pop(name, None)  # reply-cache memory of entries that are gone
        self._forget_adoptions()

    def _forget_adoptions(self) -> None:
        """A cleared cache keeps no adopted entry: a later ``retract_lookup`` must not put one back."""
        self._hit_undo.clear()
        self.__dict__.pop("_adopt_retired", None)

    def register_console_request(self, ids, request_id) -> None:
        """Link the next checkpoint plan for ``ids`` to ``request_id`` (round driver admission)."""
        from .cache_observation import register_console_request

        register_console_request(self._console_requests, ids, request_id)

    def release_console_request(self, ids, request_id) -> None:
        """Drop a registration the plan did not consume (admission failed or never planned)."""
        from .cache_observation import release_console_request

        release_console_request(self._console_requests, ids, request_id)

    def console_snapshot(self) -> dict:
        from mlx_vlm.apc import _cache_nbytes

        obs = self.observation
        rows = []
        with self.lock:
            for key, entry in self._exact_cache.items():
                logical = _cache_nbytes(entry.prompt_cache)
                physical = max(0, logical - self._kv_share.get(key, (0, 0))[1])
                rows.append(
                    obs.row(
                        key,
                        entry.extra_hash,
                        len(entry.token_ids),
                        logical,
                        physical,
                        "ram",
                    )
                )
            for key, block in self.hash_table.items():
                rows.append(
                    obs.row(
                        key,
                        "blocks",
                        len(block.token_ids),
                        block.resident_bytes(),
                        block.resident_bytes(),
                        "ram",
                    )
                )
        if self.warm is not None:
            for key, entry in list(self.warm.entries.items()):
                rows.append(
                    obs.row(
                        key,
                        entry.extra_hash,
                        len(entry.token_ids),
                        entry.raw_nbytes,
                        entry.nbytes,
                        "warm",
                    )
                )
        if isinstance(self.disk, SpillDiskStore):
            with self.disk._index_lock:
                items = list(self.disk._exact_index.items())
            for key, path in items:
                try:
                    parsed = self.disk._open_shard_header(path)
                    if parsed is None:
                        continue
                    metadata = parsed[1]
                    logical = sum(
                        int(value["data_offsets"][1]) - int(value["data_offsets"][0])
                        for value in parsed[0].values()
                    )
                    tokens = sum(
                        bool(x) for x in metadata.get("token_ids", "").split(",")
                    )
                    rows.append(
                        obs.row(
                            key,
                            metadata.get("extra_hash", "0"),
                            tokens,
                            logical,
                            path.stat().st_size,
                            "ssd",
                        )
                    )
                except OSError:
                    continue
        for tier in getattr(self.disk, "lower", ()):
            with tier._lock:
                items = list(tier.index.items())
            for key, entry in items:
                rows.append(
                    {
                        **obs.row(
                            key,
                            entry.extra_hash,
                            len(entry.tokens),
                            entry.orig,
                            entry.size,
                            "ssd",
                        ),
                        "device": tier.name,
                    }
                )
        return {
            "entries": rows,
            "events": list(obs.events),
            "event_capacity": obs.events.maxlen,
        }

    def snapshot(self) -> dict:
        """Counters and occupancy for /debug/kv-cache and /metrics."""
        snap: dict[Any, Any] = self.stats_snapshot()
        with self.lock:
            snap["entries"] = len(self._exact_cache)
            snap["entry_tokens"] = [
                len(e.token_ids) for e in self._exact_cache.values()
            ]
        snap["head_checkpoints"] = len(self._head_keys & set(self._exact_cache))
        snap["tier_hits"] = dict(self.tier_hits)
        snap["disk_superseded"] = self.disk_superseded
        snap["disk_persist_deferred"] = self.persist_deferred
        snap["disk_write_avoided_estimate_bytes"] = self.persist_avoided_estimate_bytes
        if isinstance(self.disk, SpillDiskStore):
            snap["disk_written_bytes"] = self.disk.written_bytes
        budget = getattr(self.disk, "budget", None)
        if budget is not None:
            snap["disk_written_today_bytes"] = budget.written_today()
        snap["dropped_unpersisted"] = self.dropped_unpersisted
        snap["dropped_unpersisted_covered"] = self.dropped_covered
        snap["dropped_unpersisted_lost"] = self.dropped_lost
        snap["anchor_bytes"] = self.anchor_bytes()
        snap["anchor_budget_bytes"] = self.anchor_budget_bytes()
        tiers = getattr(self.disk, "snapshot", None)
        if callable(tiers):
            snap["storage_tiers"] = tiers()
        if self.warm is not None:
            snap.update(self.warm.snapshot())
        return snap
