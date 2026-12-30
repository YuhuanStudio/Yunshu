# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/qwen4_exp/language.py Qwen4ExpQSAIndexer.select_from_projected (see vendor.json)
"""Block selection of the Qwen Sparse Attention indexer as one kernel after the score matmul.

Upstream ``Qwen4ExpQSAIndexer.select_from_projected`` scores the pooled blocks with an fp32 matmul and then runs
about twenty eager ops on the ``[B, heads, T, blocks]`` result (relu, sum over heads, divide, mask, an argpartition
made of sort / merge / partition kernels, a second mask), and the sparse kernel sorts the picked blocks again.
``select_from_projected`` below is upstream's method with everything after the matmul replaced by ``select_blocks``,
one kernel with the same result for every call (decode, verify and prefill rows; one path):

* the score of a block is the sum over heads of ``max(score, 0)`` in head order, divided by ``sqrt(head_dim)``;
  blocks at or past the row's complete-block count are ``-inf``;
* the ``top_k`` blocks are the ``top_k`` largest scores, and among equal scores at the cut the HIGHER block index
  wins: that is what the GPU ``mx.argpartition`` keeps, so the picked set equals the old path's
  (tests/unit/test_qsa_fused_select.py compares them over adversarial ties);
* picks at or past the complete count become ``-1``; the output is sorted ascending (``-1`` first), the order the
  sparse kernel sorts into, so ``qsa_decode_strided`` skips that sort for these arrays.

Few rows (decode, verify windows) on a long context use ``qsa_split_select`` (many threadgroups per row, same result).
Otherwise one threadgroup of 1024 threads per query row: a 4-pass 8-bit radix select finds the cut key, equal keys at the cut
are taken from the highest index down, and the picks are written in index order through a prefix sum.

``install`` replaces the upstream method and raises if the class or its signature is not the one patched; the
upstream source's hash is tracked in vendor.json (``just vendor-check``).
"""

from __future__ import annotations

import inspect
import logging
import math
from functools import partial
from types import SimpleNamespace
from typing import Any

import mlx.core as mx

from yunshu_engine import engagement, settings
from yunshu_engine.arch.qwen4.kernels import (
    qsa_score_slots,
    qsa_split_select,
    qsa_zen_select,
)
from yunshu_engine.kernels import gpu_probe, select

logger = logging.getLogger(__name__)
EXPECTED_SIGNATURE = ("self", "qk", "cache", "position_ids")
_SORTED: list[Any] = [
    None
]  # the last array select_blocks returned: sorted ascending, -1 first

_HEADER = """
#include <metal_simdgroup>
#include <metal_atomic>
using namespace metal;

inline int tg_exclusive_scan(int x, threadgroup int* sums, uint tid, thread int& total) {
  int local = simd_prefix_exclusive_sum(x);
  uint sg = tid / 32, lane = tid % 32;
  int sgtotal = simd_sum(x);
  if (lane == 0) sums[sg] = sgtotal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int base = 0;
  total = 0;
  for (uint i = 0; i < 32; i++) {
    int s = sums[i];
    if (i < sg) base += s;
    total += s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return base + local;
}

inline uint order_key(float v) {
  uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
"""

_SOURCE = """
  const uint tid = thread_position_in_threadgroup.x;
  const int row = int(threadgroup_position_in_grid.x);
  const int HI = int(S_shape[1]);
  const int T = int(S_shape[2]);
  const int nb = int(S_shape[3]);
  const int bi = row / T;
  const int ti = row - bi * T;
  const int comp = complete[row];
  const float inv = scale[0];
  threadgroup atomic_uint hist[256];
  threadgroup int sums[32];
  threadgroup uint sh_bin;
  threadgroup uint sh_need;

  device float* vals = V + long(row) * nb;
  for (int j = int(tid); j < nb; j += 1024) {
    float v = -INFINITY;
    if (j < comp) {
      float acc = 0.0f;
      for (int h = 0; h < HI; h++) {
        float s = S[((long(bi) * HI + h) * T + ti) * nb + j];
        acc += metal::max(s, 0.0f);
      }
      v = acc / inv;
      if (v == 0.0f) v = 0.0f;
    }
    vals[j] = v;
  }
  threadgroup_barrier(mem_flags::mem_device);

  uint need = uint(min(TOPK, nb));
  uint prefix = 0u, mask = 0u;
  for (int pass = 0; pass < 4; pass++) {
    const int shift = 24 - 8 * pass;
    if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = int(tid); j < nb; j += 1024) {
      uint key = order_key(vals[j]);
      if ((key & mask) == prefix)
        atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint cum = 0;
      int b = 255;
      for (; b > 0; b--) {
        uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (cum + c >= need) break;
        cum += c;
      }
      sh_bin = uint(b);
      sh_need = need - cum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= (sh_bin << shift);
    mask |= (255u << shift);
    need = sh_need;
  }
  // prefix is the cut key; the first `need` equal keys counted from the highest index are picked

  const int chunk = (nb + 1023) / 1024;
  const int lo = min(int(tid) * chunk, nb);
  const int hi = min(lo + chunk, nb);
  int ceq = 0;
  for (int j = lo; j < hi; j++) ceq += (order_key(vals[j]) == prefix) ? 1 : 0;
  int total_eq;
  int excl_eq = tg_exclusive_scan(ceq, sums, tid, total_eq);
  const int above_eq = total_eq - (excl_eq + ceq);

  int cvs = 0, seen = 0;
  for (int j = lo; j < hi; j++) {
    uint key = order_key(vals[j]);
    bool take = key > prefix;
    if (key == prefix) {
      take = uint(above_eq + (ceq - seen - 1)) < need;
      seen++;
    }
    if (take && j < comp) cvs++;
  }
  int total_v;
  int excl_v = tg_exclusive_scan(cvs, sums, tid, total_v);
  const int m = TOPK - total_v;
  device int* o = out + long(row) * TOPK;
  for (int i = int(tid); i < m; i += 1024) o[i] = -1;
  int pos = m + excl_v;
  seen = 0;
  for (int j = lo; j < hi; j++) {
    uint key = order_key(vals[j]);
    bool take = key > prefix;
    if (key == prefix) {
      take = uint(above_eq + (ceq - seen - 1)) < need;
      seen++;
    }
    if (take && j < comp) o[pos++] = j;
  }
"""

_KERNELS: dict[int, Any] = {}
_SCALES: dict[float, mx.array] = {}


_plan_decline = partial(select.count_decline, "qsa", "planned")


def _kernel(top_k: int) -> Any:
    kernel = _KERNELS.get(top_k)
    if kernel is None:
        kernel = _KERNELS[top_k] = mx.fast.metal_kernel(
            name=f"yunshu_qsa_select_k{top_k}",
            input_names=["S", "complete", "scale"],
            output_names=["out", "V"],
            source=_SOURCE.replace("TOPK", str(int(top_k))),
            header=_HEADER,
        )
    return kernel


def select_blocks(
    raw: mx.array, complete: mx.array, top_k: int, divisor: float
) -> mx.array:
    """Picked blocks ``[B, T, top_k]`` int32, ascending with ``-1`` first, of the raw fp32 scores
    ``[B, heads, T, blocks]``; ``complete`` is the per-row complete-block count ``[B, T]``."""
    batch, heads, rows, blocks = (int(n) for n in raw.shape)
    _C_QSA_SELECT_CALLS[0] += 1
    head_cell = _CELLS.get(heads)
    if head_cell is None:
        head_cell = _CELLS[heads] = engagement.cheap(f"qsa.select.heads.{heads}")
    head_cell[0] += 1
    if _C_QSA_SELECT_CALLS[0] == 1:
        logger.info(
            "QSA indexer block selection runs as one kernel after the score matmul (indexer heads=%d)",
            heads,
        )
    if blocks == 0:
        picked = mx.full((batch, rows, top_k), -1, dtype=mx.int32)
    else:
        scale = _SCALES.get(divisor)
        if scale is None:
            scale = _SCALES[divisor] = mx.array([divisor], dtype=mx.float32)
        if qsa_split_select.few_rows(batch * rows, blocks):
            picked = qsa_split_select.select_blocks_split(raw, complete, scale, top_k)
            _SORTED[0] = picked
            return picked
        picked = _kernel(top_k)(
            inputs=[raw, mx.contiguous(complete.astype(mx.int32).reshape(-1)), scale],
            grid=(1024 * batch * rows, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(batch * rows * top_k,), (batch * rows * blocks,)],
            output_dtypes=[mx.int32, mx.float32],
        )[0].reshape(batch, rows, top_k)
    _SORTED[0] = picked
    return picked


TILE_BYTES = (
    256 << 20
)  # fp32 block scores one tile may hold: rows are tiled so the scores stay near this at any context
MIN_TILE_ROWS = 128


def row_tile(heads: int, blocks: int) -> int:
    """Query rows per tile: the power of two whose scores (heads x rows x blocks x 4 bytes) fit ``TILE_BYTES``, at least MIN_TILE_ROWS."""
    rows = TILE_BYTES // max(1, heads * blocks * 4)
    tile = MIN_TILE_ROWS
    while tile * 2 <= rows:
        tile *= 2
    return tile


def zen_rows(query: mx.array, pooled_keys: mx.array, top_k: int) -> int:
    """Rows of a ``select_tiled`` call the ZenQSA block indexer takes, 64-aligned (0: every row stays on the path
    below). On by default (``YUNSHU_QSA_ZEN_SELECT``, opt-out kept for A/B and bisecting): the ported indexer
    scores 64 rows per threadgroup on the tensor units and selects with a 2-pass histogram, where the path below
    runs one fp32 matmul and one 1024-thread threadgroup per row."""
    if not settings.get_bool("YUNSHU_QSA_ZEN_SELECT"):
        return 0
    if not qsa_zen_select.eligible(query, pooled_keys, top_k):
        return 0
    rows = int(query.shape[2])
    return (rows // qsa_zen_select.PREFILL_ROWS) * qsa_zen_select.PREFILL_ROWS


def select_tiled(
    query: mx.array,
    pooled_keys: mx.array,
    complete: mx.array,
    top_k: int,
    divisor: float,
    keys_f32: mx.array | None = None,
) -> mx.array:
    """``select_blocks`` of ``query @ pooled_keys^T`` (fp32, ``[B, heads, T, blocks]``) for T rows, scoring ``row_tile`` rows at a time (all rows while their scores fit ``TILE_BYTES``: short contexts pay nothing).

    A prefill chunk of 2048 rows scores every pooled block of the context: heads x rows x blocks x 4 bytes plus the kernel's
    per-row scratch, about 10 KB per context token (the workspace that grew with the context: 3.0 / 4.0 / 7.0 GiB beyond the KV
    at 33K / 131K / 262K tokens with the checkpoint stores off). Rows are independent (a row's scores are dot products over the
    head dimension and its selection reads only its own row), so tiles give the same picks; the tile loop bounds the scores and the
    scratch to ``TILE_BYTES``. With ``YUNSHU_QSA_ZEN_SELECT`` on, the 64-aligned rows go to ``qsa_zen_select`` instead and the
    0-63 leftover stays here."""
    rows = int(query.shape[2])
    zen = zen_rows(query, pooled_keys, top_k)
    if zen:
        parts = [
            qsa_zen_select.zen_select(
                query[:, :, :zen], pooled_keys, complete[:, :zen], top_k, divisor
            )
        ]
        if zen < rows:
            keys = (
                pooled_keys.astype(mx.float32) if keys_f32 is None else keys_f32
            ).transpose(0, 1, 3, 2)
            parts.append(
                select_blocks(
                    query[:, :, zen:].astype(mx.float32) @ keys,
                    complete[:, zen:],
                    top_k,
                    divisor,
                )
            )
        picked = mx.concatenate(parts, axis=1)
        _SORTED[0] = picked  # ascending per row, -1 first, as each part's picks are
        return picked
    keys = (pooled_keys.astype(mx.float32) if keys_f32 is None else keys_f32).transpose(
        0, 1, 3, 2
    )
    tile = row_tile(int(query.shape[1]), int(keys.shape[-1]))
    if rows <= tile:
        return select_blocks(query.astype(mx.float32) @ keys, complete, top_k, divisor)
    parts = []
    for lo in range(0, rows, tile):
        hi = min(lo + tile, rows)
        scores = query[:, :, lo:hi].astype(mx.float32) @ keys
        parts.append(select_blocks(scores, complete[:, lo:hi], top_k, divisor))
        # evaluate the tile before the next one is built: a lazy graph keeps every tile's scores allocated until its command
        # buffer completes (measured: tiling without this left the peak at 10.9 KB per context token), and a prefill chunk takes
        # seconds, so the host wait per tile is noise
        mx.eval(parts[-1])
    picked = mx.concatenate(parts, axis=1)
    _SORTED[0] = picked  # ascending per row, -1 first, as each tile's picks are
    return picked


def is_sorted(block_indices: Any) -> bool:
    """True for the array ``select_blocks`` returned last (already ascending, ``-1`` first)."""
    return block_indices is _SORTED[0]


def _language() -> Any:
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    language = qwen4_first_module("language")
    if language is None:
        raise RuntimeError("the installed mlx-vlm has no Qwen4 language module")
    return language


def _blocks_f32(cache: Any, pooled_keys: mx.array) -> mx.array | None:
    """The fp32 copy of the pooled block keys, kept on the cache while the bf16 bank is the same array: a decode step that
    completes no block scores the same bank again, and its cast (a copy kernel per layer per token) is the identical value
    (derived state: any assignment of ``index_block_keys`` replaces the array, so the identity check drops it)."""
    if cache is None or int(pooled_keys.shape[2]) == 0:
        return None
    held = getattr(cache, "_yunshu_blocks_f32", None)
    if held is not None and held[0] is pooled_keys:
        cached: mx.array = held[1]
        return cached
    converted = pooled_keys.astype(mx.float32)
    try:
        cache._yunshu_blocks_f32 = (pooled_keys, converted)
    except AttributeError:  # a cache with slots: score without keeping the copy
        return converted
    return converted


# --- upstream's method, split so the batched plan (SPEC-27 lever e1) shares its prep:
# _indexer_prep is everything before the score matmul; select_from_projected scores and wraps ---
def _indexer_prep(self, qk, cache, position_ids):
    """The indexer's per-row prep: the query norm, the cache's indexer append, the dense
    early-return, the rope and the pooled-block assembly with its cache write-back.

    Returns None exactly where ``select_from_projected`` returns None (the dense early-return:
    a width-1 row whose whole prefix fits the indexer's budget); otherwise the artifacts
    scoring needs — ``query`` (normed and roped, ``[1, heads, seq_len, dim]``), ``pooled_keys``
    (the row's bank after write-back, ``[1, 1, nb, dim]``), ``complete_counts`` (``[1, seq_len]``),
    ``query_ends`` (``[seq_len]``, pre-broadcast), ``key_len``, ``zero_padding``,
    ``left_padding``, ``batch`` and ``seq_len``. The per-row path and the batched plan share
    this one implementation; nothing here reads or writes beyond the row's own cache."""
    batch, seq_len, _ = qk.shape
    past_len = cache.offset if cache is not None else 0
    past_index_len = getattr(cache, "index_offset", past_len)
    if position_ids is None:
        position_ids = self._default_position_ids(batch, past_len, seq_len)

    qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
    query = qk[:, :, : self.n_heads]
    raw_keys = qk[:, :, self.n_heads :].squeeze(2)
    query = self.q_layernorm(query).transpose(0, 2, 1, 3)

    if cache is not None:
        raw_keys, full_position_ids = cache.update_indexer(raw_keys, position_ids)
    else:
        full_position_ids = position_ids

    key_len = raw_keys.shape[1]
    max_complete_blocks = key_len // self.compress_ratio
    if seq_len == 1 and max_complete_blocks <= self.block_topk:
        return None

    query = self._apply_rope(query, position_ids)
    left_padding = getattr(cache, "left_padding", None)
    padding_info = _language()._qwen3_5_left_padding_info(cache)
    zero_padding = padding_info is None or padding_info[1] == 0
    if not isinstance(left_padding, mx.array) or left_padding.ndim == 0:
        left_padding = mx.zeros((batch,), dtype=mx.int32)
    else:
        left_padding = left_padding[:batch].astype(mx.int32)

    block_ids = mx.arange(max_complete_blocks, dtype=mx.int32)
    block_starts = left_padding[:, None] + block_ids[None] * self.compress_ratio
    cached_block_keys = getattr(cache, "index_block_keys", None)
    cached_block_ratio = getattr(cache, "index_block_ratio", None)
    can_reuse_blocks = (
        zero_padding
        and isinstance(cached_block_keys, mx.array)
        and cached_block_keys.ndim == 4
        and cached_block_keys.shape[0] == batch
        and cached_block_keys.shape[1] == 1
        and cached_block_keys.shape[-1] == self.head_dim
        and cached_block_keys.shape[2] <= max_complete_blocks
        and cached_block_ratio == self.compress_ratio
    )
    first_new_block = cached_block_keys.shape[2] if can_reuse_blocks else 0
    new_block_ids = mx.arange(first_new_block, max_complete_blocks, dtype=mx.int32)
    if zero_padding:
        # Use a reshape/view for batches without left padding to avoid
        # gathering the full key history. Retain already normalized and
        # rotated complete blocks on the cache, so each subsequent prefill
        # chunk only summarizes newly completed blocks.
        new_token_start = first_new_block * self.compress_ratio
        complete_key_len = max_complete_blocks * self.compress_ratio
        pooled_keys = raw_keys[:, new_token_start:complete_key_len].reshape(
            batch,
            max_complete_blocks - first_new_block,
            self.compress_ratio,
            self.head_dim,
        )
    else:
        # Compressed blocks group the tokens visible to each row. With
        # left padding they begin at different physical cache columns.
        block_token_indices = (
            block_starts[..., None]
            + mx.arange(self.compress_ratio, dtype=mx.int32)[None, None]
        )
        safe_token_indices = mx.minimum(block_token_indices, key_len - 1)
        flat_token_indices = safe_token_indices.reshape(batch, -1)
        flat_token_indices = mx.broadcast_to(
            flat_token_indices[..., None],
            (*flat_token_indices.shape, self.head_dim),
        )
        pooled_keys = mx.take_along_axis(raw_keys, flat_token_indices, axis=1)
        pooled_keys = pooled_keys.reshape(
            batch, max_complete_blocks, self.compress_ratio, self.head_dim
        )
    if max_complete_blocks > first_new_block:
        pooled_keys = mx.expand_dims(
            self.k_layernorm(
                mx.mean(pooled_keys.astype(mx.float32), axis=2).astype(raw_keys.dtype)
            ),
            axis=1,
        )
        if zero_padding:
            block_position_ids = full_position_ids[
                ..., new_block_ids * self.compress_ratio
            ]
        elif full_position_ids.ndim == 3:
            safe_block_starts = mx.minimum(block_starts, key_len - 1)
            position_indices = mx.broadcast_to(
                safe_block_starts[None],
                (full_position_ids.shape[0], *safe_block_starts.shape),
            )
            block_position_ids = mx.take_along_axis(
                full_position_ids, position_indices, axis=2
            )
        else:
            safe_block_starts = mx.minimum(block_starts, key_len - 1)
            block_position_ids = mx.take_along_axis(
                full_position_ids, safe_block_starts, axis=1
            )
        pooled_keys = self._apply_rope(pooled_keys, block_position_ids)
        if can_reuse_blocks and first_new_block > 0:
            pooled_keys = mx.concatenate([cached_block_keys, pooled_keys], axis=2)
    else:
        pooled_keys = (
            cached_block_keys
            if cached_block_keys is not None
            else mx.zeros((batch, 1, 0, self.head_dim), dtype=raw_keys.dtype)
        )

    if zero_padding and cache is not None:
        cache.index_block_keys = pooled_keys
        cache.index_block_ratio = self.compress_ratio
    elif cache is not None:
        clear_index_blocks = getattr(cache, "clear_index_blocks", None)
        if callable(clear_index_blocks):
            clear_index_blocks()

    query_ends = past_index_len + mx.arange(seq_len, dtype=mx.int32) + 1
    visible_counts = mx.maximum(query_ends[None] - left_padding[:, None], 0)
    complete_counts = visible_counts // self.compress_ratio

    return SimpleNamespace(
        query=query,
        pooled_keys=pooled_keys,
        complete_counts=complete_counts,
        query_ends=query_ends,
        key_len=key_len,
        zero_padding=zero_padding,
        left_padding=left_padding,
        batch=batch,
        seq_len=seq_len,
    )


def select_from_projected(self, qk, cache, position_ids):
    """Upstream's method with the selection after the score matmul replaced (module docstring)."""
    prepped = _indexer_prep(self, qk, cache, position_ids)
    if prepped is None:
        return None
    # Score in float32, as the reference does: which blocks win is a discrete
    # choice, and rounding the products flips the ones near the cut-off.
    selected_blocks = select_tiled(
        prepped.query,
        prepped.pooled_keys,
        prepped.complete_counts,
        self.block_topk,
        math.sqrt(self.head_dim),
        keys_f32=_blocks_f32(cache, prepped.pooled_keys),
    )
    return SimpleNamespace(
        selected_blocks=selected_blocks,
        query_ends=mx.broadcast_to(
            prepped.query_ends[None], (prepped.batch, prepped.seq_len)
        ),
        complete_counts=prepped.complete_counts,
        left_padding=prepped.left_padding,
        key_len=prepped.key_len,
        zero_padding=prepped.zero_padding,
    )


# --- the batched decode selection plan (SPEC-27 lever e1): one score launch + one select for
# every sparse row of a qsa_rows batch, instead of the per-row fp32 score matmul each row runs ---


def _planned_selection(
    selected_blocks: mx.array, prepped: SimpleNamespace
) -> SimpleNamespace:
    """The per-row selection the plan hands a row: the fields the base ``select_from_projected``
    returns, with the row's own prepped artifacts."""
    return SimpleNamespace(
        selected_blocks=selected_blocks,
        query_ends=mx.broadcast_to(
            prepped.query_ends[None], (prepped.batch, prepped.seq_len)
        ),
        complete_counts=prepped.complete_counts,
        left_padding=prepped.left_padding,
        key_len=prepped.key_len,
        zero_padding=prepped.zero_padding,
    )


def plan_rows_selection(
    attention: Any,
    packed_index: mx.array,
    caches: list,
    positions: list,
    masks: list,
    width: int,
    current: dict,
):
    """The batched decode selection plan for ``qsa_rows``' uniform-width batch (SPEC-27 lever e1).

    One ``qsa_score_slots.score_slots`` launch scores every sparse row's query window against its
    own pooled bank read in place, and one ``select_blocks`` call picks for all rows -- instead of
    the per-row fp32 score matmul + selection each row's ``_qsa_attention`` runs today. Returns
    None -- every row keeps the per-row flow -- unless the whole batch qualifies; otherwise
    returns the instance shadow for ``attention.indexer.select_from_projected``, which the caller
    installs for the row loop and tears down with ``del`` in its finally, exactly like the
    rows-tail plan.

    Qualification (any miss declines the whole batch before any cache is touched): width 1 or 2
    (the widths ``_qsa_attention`` serves in one ``select_from_projected`` call -- a wider window
    splits into ordered pairs and re-projects slices); at most ``qsa_score_slots.MAX_SLOTS`` rows
    (the kernel's named bank pointers; chunking beyond that is a follow-up); bf16 projections;
    exact ``QSAKVCache`` rows, no mask (or the two-position "causal"), 2-D positions, zero left padding; no row whose window the
    sparse-start boundary splits under either offset reading -- the base flow reads the cache's
    index offset before its own append, the plan's row loop reads it after pass 1 appended the
    row's keys, and a split at row time would hand one row's width-w plan to two width-1 calls;
    and not every row predicted dense (``(index_offset + width) // ratio <= topk`` -- the base
    flow's early-return / verify discard on the same offset), which scores nothing.

    Pass 1 runs the shared ``_indexer_prep`` once per row -- the same appends, early-return and
    pooled assembly (with write-back) the base flow performs, so the caches end in the base flow's
    state and no row's prep runs twice. A row the base flow would discard (the width-1 dense
    early-return; a width-2 row whose ``key_len // ratio`` fits the budget, which
    ``_qsa_attention`` throws away after scoring it) is planned as None without scoring: the
    width-2 case is the scoring repeat this lever removes. The sparse rows' queries stack (a tiny
    copy), their banks stay in their caches, and one batched score + select produces every pick.
    A kernel decline (shapes outside the contract) falls back to the per-row ``select_tiled`` on
    the already-prepped artifacts -- the base flow's scoring, from where the prep stands.

    The shadow answers each row from the plan (``current["row"]`` names it, as the row loop sets
    it); a call from outside the planned rows raises -- the plan pre-ran every row's prep, so the
    base method would append the row's indexer keys a second time."""
    if gpu_probe.caps().threadgroup_capped:
        # The batched select launches 1024 threads a row (g13/g14 cap at 896):
        # every row keeps the per-row flow (omlx e03190e3 parity).
        _plan_decline("threadgroup cap")
        return None
    indexer = attention.indexer
    ratio = int(indexer.compress_ratio)
    topk = int(indexer.block_topk)
    n = len(caches)
    if width not in (1, 2) or not 2 <= n <= qsa_score_slots.MAX_SLOTS:
        _plan_decline("shape")
        return None
    if (
        packed_index.dtype != mx.bfloat16
        or packed_index.ndim != 3
        or packed_index.shape[0] != n
        or packed_index.shape[1] != width
    ):
        _plan_decline("projections")
        return None
    if len(positions) != n or len(masks) != n:
        _plan_decline("shape")
        return None
    ql = _language()
    sparse_start = (topk + 1) * ratio
    dense_predicted = 0
    for cache, mask, pos in zip(caches, masks, positions, strict=True):
        # named one by one: the counter is how a served engine says which of them it meets
        if type(cache) is not ql.QSAKVCache:
            _plan_decline("row contract: cache type")
            return None
        # "causal" is the model's mask for a two-position window (MTP's pending token + draft): the sparse path
        # asks the attention kernel for causal attention and hands it no mask, so it is the plan's None
        if mask is not None and not (isinstance(mask, str) and mask == "causal"):
            _plan_decline("row contract: mask")
            return None
        if pos is None or pos.ndim != 2:
            _plan_decline("row contract: positions")
            return None
        padding_info = ql._qwen3_5_left_padding_info(cache)
        if padding_info is not None and padding_info[1] != 0:
            _plan_decline("left padding")
            return None
        past_index_len = getattr(cache, "index_offset", cache.offset)
        if isinstance(past_index_len, mx.array):
            _plan_decline("row contract: traced offset")
            return None
        past = int(past_index_len)
        for probe in (past, past + width):
            if probe + 1 < sparse_start <= probe + width:
                _plan_decline("sparse-start split")
                return None
        if (past + width) // ratio <= topk:
            dense_predicted += 1
    if dense_predicted == n:
        _plan_decline("all dense")
        return None

    _C_QSA_PLANNED_CALLS[0] += 1
    if _C_QSA_PLANNED_CALLS[0] == 1:
        logger.info(
            "QSA decode block selection plans one batched score across the rows (per-slot kernel)"
        )
    planned: dict = {}
    sparse: list = []
    for b, (cache, pos) in enumerate(zip(caches, positions, strict=True)):
        prepped = _indexer_prep(indexer, packed_index[b : b + 1], cache, pos)
        # None: the width-1 dense early-return. key_len // ratio <= topk: the verify discard
        # _qsa_attention applies after a scored selection -- both take the dense path and need no
        # picks, and the prep's side effects (the indexer append, the block write-back) have
        # already run exactly as the base flow's would.
        if prepped is None or prepped.key_len // ratio <= topk:
            planned[b] = None
            _C_QSA_PLANNED_DENSE_ROWS[0] += 1
            continue
        sparse.append((b, prepped))
    divisor = math.sqrt(int(indexer.head_dim))
    if sparse:
        queries = mx.concatenate([prepped.query for (_, prepped) in sparse], axis=0)
        sheet = qsa_score_slots.score_slots(
            queries,
            [prepped.pooled_keys[0, 0] for (_, prepped) in sparse],
            [int(prepped.pooled_keys.shape[2]) for (_, prepped) in sparse],
        )
        if sheet is None:
            # the kernel declined the shapes: the base flow's own scoring from the same artifacts
            _C_QSA_PLANNED_FALLBACK[0] += len(sparse)
            for b, prepped in sparse:
                selected = select_tiled(
                    prepped.query,
                    prepped.pooled_keys,
                    prepped.complete_counts,
                    topk,
                    divisor,
                    keys_f32=_blocks_f32(caches[b], prepped.pooled_keys),
                )
                planned[b] = _planned_selection(selected, prepped)
        else:
            picks = select_blocks(
                sheet,
                mx.concatenate(
                    [prepped.complete_counts for (_, prepped) in sparse], axis=0
                ),
                topk,
                divisor,
            )
            for i, (b, prepped) in enumerate(sparse):
                planned[b] = _planned_selection(picks[i : i + 1], prepped)
    _C_QSA_PLANNED_ROWS[0] += len(sparse)

    def shadow(qk, cache, position_ids):
        got = current.get("row")
        if got is not None and got[1] in planned:
            return planned[got[1]]
        # unreachable from qsa_rows (every select call happens inside the row loop, which names
        # its row first); a call from anywhere else would re-run a prep the plan already ran, so
        # it fails the step instead of appending the row's indexer keys twice
        raise RuntimeError(
            "a planned QSA selection step was asked for a row outside its batch"
        )

    return shadow


from yunshu_engine.kernels import install_registry
from yunshu_engine.kernels.patching import PatchSet

_C_QSA_PLANNED_CALLS = engagement.cheap("qsa.planned.calls")
_C_QSA_PLANNED_DENSE_ROWS = engagement.cheap("qsa.planned.dense_rows")
_C_QSA_PLANNED_FALLBACK = engagement.cheap("qsa.planned.fallback")
_C_QSA_PLANNED_ROWS = engagement.cheap("qsa.planned.rows")
_C_QSA_SELECT_CALLS = engagement.cheap("qsa.select.calls")
_CELLS: dict[int, list[int]] = {}  # per-head-count cells, created on first use

_PATCHES = PatchSet()


def install(model: Any) -> None:
    """Replace ``Qwen4ExpQSAIndexer.select_from_projected`` (idempotent); raises if upstream's class is not the one
    this method was written against."""
    if gpu_probe.caps().threadgroup_capped:
        # g13/g14 cap threadgroups below the 1024 the select kernel bakes in: the
        # indexer keeps its own selection (omlx e03190e3 parity).
        logger.warning(
            "Qwen4 QSA: this GPU caps threadgroups below 1024 threads — keeping the "
            "upstream indexer selection"
        )
        return
    cls = _language().Qwen4ExpQSAIndexer
    current = cls.select_from_projected
    if getattr(current, "_yunshu_fused_select", False):
        return
    names = tuple(inspect.signature(current).parameters)
    if names != EXPECTED_SIGNATURE:
        raise RuntimeError(
            f"Qwen4ExpQSAIndexer.select_from_projected is {names}, patched as {EXPECTED_SIGNATURE}: "
            "review kernels/qsa_fused_select.py against the new upstream source (just vendor-check)"
        )
    select_from_projected._yunshu_fused_select = True  # type: ignore[attr-defined]
    for _, module in model.named_modules():
        if isinstance(module, cls) and not getattr(
            type(module).select_from_projected, "_yunshu_fused_select", False
        ):
            _PATCHES.bind(module, "select_from_projected", select_from_projected)


def uninstall() -> None:
    """Put back the indexer's own ``select_from_projected``."""
    _PATCHES.restore()


install_registry.register(
    "arch.qwen4.kernels.qsa_fused_select", uninstall, patches=_PATCHES
)
