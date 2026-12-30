# Upstream (inspired): Blaizzy/mlx-vlm (MIT) models/qwen4_exp/language.py, speculative/drafters/mtp_base.py, speculative/cache_state.py @ 92b31ad3
"""Qwen3.8-Flash-Next (Qwen4: HC + QSA + GDN + MoE + PLE) rows on the round driver.

The driver keeps everything that is not the model: span planning, APC, replay, sampling,
drafting policy, cancel, events. This module is the model side for the Flash-Next layout, behind the
same interface the Qwen3.5 side has (``forward.lane_forward`` / ``batch.DecodeBatch`` /
``mtp.MTPHead``):

- ``prefill``: one prompt span through the model's own forward on the row's caches; returns the
  pre-mixer hyper-connection (HC) state ``[T, hc * D]``. Logits and the MTP head both read that state.
- ``logits``: HC state -> final mixer -> LM head (the speculative readout, row-invariant).
- ``FlashNextBatch``: the decoding rows. Every row keeps its own caches (a ``QSAKVCache`` per attention
  layer carrying the QSA indexer keys and block summaries, an ``ArraysCache`` per GDN layer carrying the
  recurrent state, the conv window and, on PLE layers, the n-gram token history and short-conv window), so
  per-row state is isolated by construction. A step packs the rows' windows (1 or 2 positions) into one
  forward whose weight-bearing ops (fused HC kernels, router + routed/shared experts) run once over all
  rows, while PLE, GDN and QSA run per row on the row's cache; every row's result is the bits of the same
  window verified alone (``speculative_verify_hidden``), so solo == concurrent and spec on == off.
  Rows commit through upstream's speculative cache transactions.
- ``FlashNextHead``: the checkpoint's native MTP head (HC state in, HC state out) per row on a
  per-row ``QSAKVCache``; positions are the head cache offsets.
"""

from __future__ import annotations

import logging
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import engagement, fallbacks, module_cache
from yunshu_engine.arch.qwen4.family import is_qwen4_module_name, qwen4_first_module
from yunshu_engine.arch.qwen4.kernels.omlx_counters import COUNTERS
from yunshu_engine.blocks import span
from yunshu_engine.blocks.draft_chain import draft_chain
from yunshu_engine.blocks.mlp import layer_mlps
from yunshu_engine.blocks.speculative import DRIVER_MAX_ROWS, check_rows, window_spans
from yunshu_engine.round_driver import contracts
from yunshu_engine.round_driver.decode_set import DecodeSet

# rows one selection plan takes: the score kernel's named banks (kernels/qsa_score_slots.MAX_SLOTS; test_audit_b480)
_MAX_PLANNED_ROWS = 12
_C_QSA_PLANNED_ALL_DENSE = engagement.cheap("select.decline.qsa.planned.all dense")
# packed steps whose rows' windows differed in width: groups of two or more rows run as one batch each, and
# rows alone at their width
_C_QSA_WIDTH_GROUPS = engagement.cheap("qsa.width_groups")
_C_QSA_LONE_ROWS = engagement.cheap("qsa.width_lone_rows")

logger = logging.getLogger(__name__)

# Per-call telemetry of the Qwen4 decode path: engagement's unlocked cell pattern (engagement.cheap
# -- "a call site too hot for the lock in count (every projection of every decode step)"), which
# these sites are: the compiled-segment replay path re-counts every call (78+/step) because the
# replay skips the body's own counters. The names are the same engagement counters omlx_decode
# counts on its eager path; snapshot()/reset()/untraced() treat a cell exactly like a counted name.
_HC_CELL = engagement.cheap("qwen4_omlx_hc")
_MOE_CELL = engagement.cheap("qwen4_omlx_moe")
_MOE_WINDOW_CELL = engagement.cheap("qwen4_omlx_moe_window")
# the batched q/k tail of the uniform width-1 decode rows (qwen4_attn_prologue.qk_norm_rope_rows):
# plans built vs declined (a declined row runs the base per-row flow, bits unchanged)
_TAIL_ON = engagement.cheap("qwen4_qsa_tail_rows")
_TAIL_OFF = engagement.cheap("qwen4_qsa_tail_declined")
# the batched decode block selection (qsa_fused_select.plan_rows_selection, SPEC-27 lever e1):
# plans built vs declined (a declined batch runs the per-row selection, picks unchanged)
_SEL_ON = engagement.cheap("qwen4_qsa_sel_rows")
_SEL_OFF = engagement.cheap("qwen4_qsa_sel_declined")
# the batched decode attention (qsa_attn_slots.attend_slots, SPEC-27 lever e2): planned batches
# whose rows attend in chunked launches vs declined (a declined row runs the per-row dispatch)
_SLOTS_ON = engagement.cheap("qwen4_qsa_attn_slots_rows")
_SLOTS_OFF = engagement.cheap("qwen4_qsa_attn_slots_declined")

_OMLX_DECODE: Any = None


def _omlx():
    """omlx_decode resolved once (it is not a runtime-variant module -- row_exact_qmv and friends
    are): the per-call import cost ~0.5-1 µs x 78+ calls/step; first-use loading is unchanged."""
    global _OMLX_DECODE
    if _OMLX_DECODE is None:
        from yunshu_engine.arch.qwen4.kernels import omlx_decode as _m

        _OMLX_DECODE = _m
    return _OMLX_DECODE


MAX_CHAIN = (
    2  # default positions per row in one packed step: the pending token and one draft
)


class Tune:
    # Drafts per round of a lone MTP row (the cost-aware allocator still picks the depth by measured rates). Measured 2026-12-05 on
    # Flash-Next oQ2.5e (M5 Max, solo, greedy): block 4 vs 2 code1k 90 -> 105 tok/s, math 93 -> 112; the head's depth-2/3 acceptance
    # is 85-89 % there. With 4 rows the packed window cost more than it landed (block 4: 146 -> 121 aggregate), so a lone row only.
    SOLO_DRAFT = 3


HEAD_ROWS = 8  # rows per LM-head call on a 5/8-bit head (head_logits)
PACK_ROWS = 16  # rows of one fused-kernel pack (kernels/tf_flash_next MAX_ROWS)
# Deepest copied run: the verify width the Flash-Next chain verify is certified bit-equal to plain decode for (a 15-wide
# copy chain differed by 1e-4 logprob at turn 2 on the DFlash rows and was cut).
COPY_DEPTH = 7


def media_of(row: Any) -> tuple[int, bool]:
    """``(rope_delta, multimodal)`` of a driver row: (0, False) for a text prompt."""
    req = row.req
    return int(req.rope_delta), req.position_ids is not None


def decode_caches(driver: Any, row: Any) -> list | None:
    """A finished MTP-head row's target caches followed by its head cache cut to the kept positions: the
    layout of the drafting APC salt, so the next turn can restore the reply. None for other rows."""
    head = getattr(driver, "head", None)
    caches = getattr(head, "caches", {}).get(id(row)) if head is not None else None
    if caches is None:
        return None
    lane = getattr(driver, "dflash", None)
    if lane is not None and getattr(lane, "head", None) is not None:
        lane.sync_head(
            [row]
        )  # dmtp: positions a lane round committed are still pending
    if int(caches[0].offset) < row.n:
        return None  # the head did not absorb every kept position (it lags the target)
    # the head absorbed the last window before its length was known: positions past the kept ones go
    assert head is not None
    head._sync(caches, row.n)
    return list(row.cache) + list(caches)


def is_flash_next(language_model: Any) -> bool:
    """The driver's target is a Qwen4 (Flash-Next) language model: structural, by the module its classes come from (the
    family's upstream language module), never by the config's ``model_type`` string."""
    inner = getattr(language_model, "model", None)
    return any(
        is_qwen4_module_name(getattr(type(m), "__module__", ""))
        for m in (language_model, inner)
    )


# the QSA indexer arrays of a Flash-Next cache: the driver's cache_buffers returns them with keys / values
INDEXER_ARRAYS = ("index_keys", "index_position_ids", "index_block_keys")
contracts.register_cache_buffers(*INDEXER_ARRAYS)


def cache_arrays(cache: list) -> list:
    """Every array a row's Flash-Next cache keeps between steps (KV, QSA indexer, GDN / PLE state)."""
    out: list = []
    for c in cache:
        kv = contracts.kv_arrays(c)
        if kv:
            out += kv
            for name in INDEXER_ARRAYS:
                a = getattr(c, name, None)
                if isinstance(a, mx.array):
                    out.append(a)
        else:
            out += [a for a in getattr(c, "cache", ()) if isinstance(a, mx.array)]
    return out


# ── prompt spans ─────────────────────────────────────────────────────────
def prefill(
    language_model: Any, seg: Any, *, capture_ids=(), captured: list | None = None
) -> mx.array:
    """One prompt span on the row's caches: the HC state of every span position ``[T, hc * D]``.

    The model's own call: a 1-token span takes the batch-invariant decode forward, longer spans the
    prefill forward (the sparse QSA prefill kernels, chunked GDN), exactly as the speculative lane
    and the batch generator prefilled it. With split-invariant prefill engaged (``Segment.split``: lane
    projections and the NAX atoms) a span runs inside the prefill scope (a short tail inside the tail scope)
    and no prompt row takes the decode forward. ``skip_logits``: only the last prompt row's logits are read."""
    with _span_scope(int(seg.tokens.shape[0]), seg.split):
        return _prefill(language_model, seg, capture_ids, captured)


def _span_scope(rows: int, split: bool):
    """The split-invariant prefill scope of a span of ``rows`` rows (a no-op until split mode is engaged)."""
    import contextlib

    from yunshu_engine.kernels import gdn_prefill

    return gdn_prefill.span_scope(rows, True) if split else contextlib.nullcontext()


def _prefill(language_model: Any, seg: Any, capture_ids, captured) -> mx.array:
    inputs = seg.tokens[None].astype(mx.int32)
    media = {}
    if seg.embeds is not None:
        media["inputs_embeds"] = seg.embeds[None]
    if seg.position_ids is not None:
        media["position_ids"] = seg.position_ids[:, None, :]
    if media:
        return _prefill_media(
            language_model, inputs, seg.cache, media, capture_ids, captured
        )
    if captured is not None and capture_ids:
        # DFlash2 features: the stream mean of the completed layers (``qwen4_dflash``)
        from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash

        ids = list(capture_ids)
        if inputs.shape[1] == 1 and not seg.split:
            out, hidden = qwen4_dflash.capture_forward(
                language_model, inputs, seg.cache, ids, skip_logits=True
            )
            captured.extend(x[0] for x in out.hidden_states)
            return cast(mx.array, hidden[0])
        sink: list = []
        token = qwen4_dflash._PREFILL_CAPTURE.set(
            (
                qwen4_dflash.capture_selection(language_model.model, ids),
                sink,
                language_model.args.hc_count,
                language_model.args.hidden_size,
            )
        )
        try:
            out = language_model(
                inputs, cache=seg.cache, return_hidden=True, skip_logits=True
            )
        finally:
            qwen4_dflash._PREFILL_CAPTURE.reset(token)
        if len(sink) != len(set(ids)):
            raise ValueError("Qwen4 DFlash capture layer is outside the target")
        captured.extend(x[0] for x in sink)
        return cast(mx.array, out.hidden_states[0][0])
    out = language_model(inputs, cache=seg.cache, return_hidden=True, skip_logits=True)
    return cast(mx.array, out.hidden_states[0][0])


def _prefill_media(
    lm: Any, inputs, cache, media: dict, capture_ids, captured
) -> mx.array:
    """A media prompt's span (prompt embeddings, mRoPE positions) on the row's caches. The model's inner
    call, not ``lm(...)``: that one reads the process-global rope state of the last media prompt, while
    these positions belong to this row."""
    ids = list(capture_ids) if captured is not None else []
    one = (
        inputs.shape[1] == 1 and not span.split_active()
    )  # inside the segment's split scope
    if one and ids:
        from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash

        out, hidden = qwen4_dflash.capture_forward(
            lm, inputs, cache, ids, skip_logits=True, **media
        )
        captured.extend(x[0] for x in out.hidden_states)
        return cast(mx.array, hidden[0])
    if one:
        out = lm._batch_invariant_decode(inputs, cache=cache, skip_logits=True, **media)
        return cast(mx.array, out.hidden_states[0][0])
    sink: list = []
    token = None
    if ids:
        from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash

        feats: list = []
        token = qwen4_dflash._PREFILL_CAPTURE.set(
            (
                qwen4_dflash.capture_selection(lm.model, ids),
                feats,
                lm.args.hc_count,
                lm.args.hidden_size,
            )
        )
    try:
        lm.model(inputs, cache=cache, capture_layer_ids=[], hidden_sink=sink, **media)
    finally:
        if token is not None:
            from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash

            qwen4_dflash._PREFILL_CAPTURE.reset(token)
    if ids:
        if len(feats) != len(set(ids)):
            raise ValueError("Qwen4 DFlash capture layer is outside the target")
        captured.extend(x[0] for x in feats)
    return cast(mx.array, sink[0][0])


def logits(language_model: Any, hidden: mx.array) -> mx.array:
    """Logits ``[R, V]`` of HC states ``[R, hc * D]``: the final mixer, then the row-invariant head."""
    return head_logits(language_model, hidden)


def _sliced_head(language_model: Any) -> bool:
    """The head runs the exact verify qmv kernel at every row count: an affine 5/8-bit head.

    That kernel holds ``R`` rows of accumulators per thread and spills past 8 rows (the 8-bit Flash-Next
    head: 1.9 ms per 8 rows, 36 ms per 16, 1.58 s per 128). Its per-row arithmetic does not depend on
    ``R``, so slices give the same bits. A 4-bit head is left alone: it switches kernels by row count
    (streamed at 6-8, token-tiled from 9)."""
    if getattr(language_model.args, "tie_word_embeddings", False):
        return False
    head = getattr(language_model, "lm_head", None)
    bits = getattr(head, "bits", 0)
    return getattr(head, "mode", None) == "affine" and bits in (5, 8)


def head_logits(language_model: Any, x: mx.array) -> mx.array:
    """``speculative_logits_from_hidden`` of rows ``[R, W]`` (HC states or mixed states), at most
    HEAD_ROWS rows per head call when the head is the spilling qmv (``_sliced_head``)."""
    rows = int(x.shape[0])
    if rows <= HEAD_ROWS or not _sliced_head(language_model):
        return cast(mx.array, language_model.speculative_logits_from_hidden(x[None])[0])
    return mx.concatenate(
        [
            language_model.speculative_logits_from_hidden(x[i : i + HEAD_ROWS][None])[0]
            for i in range(0, rows, HEAD_ROWS)
        ]
    )


# ── packed decode / verify window ────────────────────────────────────────
def _compute_dtype(lm: Any) -> Any:
    """The dtype the embedding hands the layers (a quantized table dequantizes to its scales' dtype)."""
    table = lm.model.embed_tokens
    scales = getattr(table, "scales", None)
    return scales.dtype if scales is not None else table.weight.dtype


def _note_unfused(lm: Any, dtype: Any) -> None:
    """Counted: an installed fused Flash-Next pack that this call cannot take (upstream layer loop)."""
    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward

    if not tf_hc_forward._STATE["installed"]:
        return  # not installed (feature off or device): install-time, not a fallback
    from yunshu_engine import fallbacks

    fallbacks.record(
        "flashnext_fused_pack",
        lambda: (
            f"dtype={dtype} device={mx.default_device()} hc_eligible={tf_hc_forward.eligible(lm.model)}: upstream layer loop"
        ),
    )


def _fused_ready(lm: Any, dtype: Any) -> bool:
    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward

    return bool(
        tf_hc_forward._STATE["installed"]
        and dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
        and tf_hc_forward.eligible(lm.model)
    )


def _prepare(lm: Any, tokens: list, caches: list, media: list | None = None):
    """Per row: the position ids and a speculative cache transaction (``_speculative_verify``'s prologue).

    ``media[b] = (rope_delta, multimodal)`` of a media row: positions continue after the prompt's mRoPE
    offset, and a multimodal row's are the three-axis form the model's own verifier uses there."""
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    model = lm.model
    positions, transactions = [], []
    try:
        # queue any lazy prefix-cache writes before the verifier appends to the same buffers (one call for every row)
        mx.async_eval(
            [
                a
                for cache in caches
                for entry in cache
                for a in contracts.state_arrays(entry)
            ]
        )
        for b, (t, cache) in enumerate(zip(tokens, caches, strict=True)):
            offset = int(cache[model.fa_idx].offset)
            delta, multimodal = media[b] if media else (0, False)
            pos = (offset + int(delta) + mx.arange(t.shape[1], dtype=mx.int64))[None]
            if multimodal:
                pos = mx.broadcast_to(pos[None], (3, 1, t.shape[1]))
            positions.append(pos)
            transactions.append(start_speculative_cache(cache, t.shape[1]))
    except BaseException:
        for transaction in transactions:
            abort_window(transaction)
        raise
    return positions, transactions


def _plan_rows_tail(
    attention: Any,
    packed_qkv: tuple,
    positions: list,
    masks: list,
    caches: list,
    current: dict,
):
    """The batched q/k tail of uniform width-1 rows, or None (the base per-row flow takes them).

    Every row must be a plain dense QSA decode row: an exact ``QSAKVCache`` (the prologue's own
    ``update_and_fetch`` path), no mask, 2-D positions, the prologue's usable shape / rope / weight
    contract on the stacked projections, and the indexer's dense early-return predicted from the
    cache state -- ``(index_len + 1) // compress_ratio <= block_topk`` is exactly the ``selection is
    None`` branch the row's ``select_from_projected`` takes after it appends this token's key. A row
    whose selection would be sparse keeps the base flow (the sparse mask path is the base's).

    The plan hoists the q/k norm + MRoPE out of the per-row ``_prepare_projected_qkv`` calls: one
    ``mx.fast.rms_norm`` per operand over the stacked rows (row-invariant and bit-equal to the
    per-row mean tail -- gap26) plus one rope kernel over the normed rows, and shadows
    ``attention._prepare_projected_qkv`` with a closure that hands each row its precomputed slice and
    otherwise runs the base method's own lines (gate split, values transpose, cache update). The
    indexer replay, sdpa, gate and o_proj stay the base per-row calls, so each row's output is the
    bits of the same window run alone. Anything unexpected at call time (a mask, position
    embeddings, a wider window) falls the row back to the captured base method."""
    ql = qwen4_first_module("language")
    if ql is None:
        return None
    indexer = attention.indexer
    topk = int(indexer.block_topk)
    ratio = int(indexer.compress_ratio)
    for cache, mask in zip(caches, masks, strict=True):
        if type(cache) is not ql.QSAKVCache or mask is not None:
            return None
        index_keys = cache.index_keys
        index_len = int(index_keys.shape[1]) if index_keys is not None else 0
        if (index_len + 1) // ratio > topk:
            return None
    for p in positions:
        if p.ndim != 2:
            return None
    q_stack, k_stack = packed_qkv[0], packed_qkv[1]
    pos_stack = mx.concatenate(positions, axis=0)
    from yunshu_engine.arch.qwen4.kernels import qwen4_attn_prologue as prologue

    if not prologue.usable(attention, q_stack, k_stack, pos_stack, None):
        return None
    q_out, k_out = prologue.qk_norm_rope_rows(attention, q_stack, k_stack, pos_stack)
    heads = int(attention.num_attention_heads)
    kv = int(attention.num_key_value_heads)
    # the class's method, not the instance's: the fallback must reach the base flow even if a
    # shadow were somehow live at capture time (an instance capture would recurse into itself)
    base_prep = type(attention)._prepare_projected_qkv

    def prep(q_proj, keys, values, cache, position_ids, position_embeddings, mask):
        if mask is not None or position_embeddings is not None or q_proj.shape[1] != 1:
            return base_prep(
                attention,
                q_proj,
                keys,
                values,
                cache,
                position_ids,
                position_embeddings,
                mask,
            )
        batch, length, _ = q_proj.shape
        b = current["row"][1]
        values = values.reshape(batch, length, kv, -1).transpose(0, 2, 1, 3)
        _, gate = mx.split(q_proj.reshape(batch, length, heads, -1), 2, axis=-1)
        gate = gate.reshape(batch, length, -1)
        segments = getattr(cache, "update_segments", None)
        got = segments(k_out[b : b + 1], values) if segments is not None else None
        keys, values = (
            got if got is not None else cache.update_and_fetch(k_out[b : b + 1], values)
        )
        return q_out[b : b + 1], keys, values, gate, mask

    return prep


def _rows_tail(
    attention: Any,
    packed_qkv: tuple,
    positions: list,
    masks: list,
    caches: list,
    width: int,
    current: dict,
):
    """``_plan_rows_tail`` for the packed rows, counted: the structural declines (a verify width,
    a lone row) keep the base flow uncounted -- they were never tail rows."""
    if width != 1 or len(caches) < 2:
        return None
    tail = _plan_rows_tail(attention, packed_qkv, positions, masks, caches, current)
    (_TAIL_ON if tail is not None else _TAIL_OFF)[0] += 1
    return tail


def _rows_selection(
    attention: Any,
    packed_index: mx.array,
    caches: list,
    positions: list,
    masks: list,
    width: int,
    current: dict,
):
    """``qsa_fused_select.plan_rows_selection`` for the packed rows: the batched decode selection
    plan (SPEC-27 lever e1) -- one per-slot score launch + one select for every sparse row's
    window instead of the per-row fp32 score matmul. The plan's own counters record the rows it
    scored and every whole-batch decline; the cells here count engagement the way the tail plan's
    do (a declined batch runs the per-row selection, picks unchanged)."""
    from yunshu_engine.arch.qwen4.kernels.qsa_fused_select import (
        plan_rows_selection,
    )

    dense_before = _C_QSA_PLANNED_ALL_DENSE[0]
    plan = plan_rows_selection(
        attention, packed_index, caches, positions, masks, width, current
    )
    (_SEL_ON if plan is not None else _SEL_OFF)[0] += 1
    if plan is None and _C_QSA_PLANNED_ALL_DENSE[0] == dense_before:
        fallbacks.record("qwen4_qsa_unplanned", f"{len(caches)} rows, width {width}")
    return plan


def _slots_gate(attention: Any) -> bool:
    """The batch-level gates for the batched attention launch (qsa_attn_slots.attend_slots,
    SPEC-27 lever e2): Metal, and the shape contract the per-row plan selection enforces
    (q_heads % kv_heads, d_size % 32 -- the plan's own gates already carry the width, the mask,
    the padding, the cache type, the sparse-start boundary and the bf16 projections). A selection
    plan must be installed: its shadow is what classifies the rows without re-running any prep."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    q_heads = int(attention.num_attention_heads)
    kv_heads = int(attention.num_key_value_heads)
    d_size = int(attention.head_dim)
    if kv_heads <= 0 or q_heads % kv_heads != 0 or d_size <= 0 or d_size % 32 != 0:
        return False
    return int(attention.indexer.compress_ratio) > 0


def _attend_collected(attention: Any, fwd: Any, out: list, collected: list, width: int):
    """The batched attend and the per-row epilogue for the collected sparse rows: one
    attend_slots launch per chunk of rows (each row's cache read through named pointers -- the
    caches are separate allocations, so no batch stride exists across them), then each row's two
    epilogue lines, which are ``_qsa_attention``'s sparse decode tail verbatim (the transpose and
    reshape, then the gated output projection). A batch the kernel declines runs the per-row
    dispatch on the same collected artifacts -- the row's cache append already happened in
    ``_prepare``, so nothing re-runs."""
    from yunshu_engine.arch.qwen4.kernels.qsa_attn_slots import attend_slots
    from yunshu_engine.arch.qwen4.kernels.qsa_decode_strided import (
        dispatch_qsa_attention,
    )

    block_size = int(attention.indexer.compress_ratio)
    queries = mx.concatenate([q for (_, _, q, _, _, _, _) in collected], axis=0)
    picks = mx.concatenate(
        [s.selected_blocks for (_, _, _, _, _, _, s) in collected], axis=0
    ).reshape(len(collected) * width, -1)
    ends = mx.concatenate(
        [s.query_ends for (_, _, _, _, _, _, s) in collected], axis=0
    ).reshape(-1)
    outs = attend_slots(
        queries,
        [k for (_, _, _, k, _, _, _) in collected],
        [v for (_, _, _, _, v, _, _) in collected],
        picks,
        ends,
        scale=attention.scale,
        block_size=block_size,
    )
    for i, (b, c, q, k, v, gate, s) in enumerate(collected):
        if outs is None:
            output = dispatch_qsa_attention(
                q,
                k,
                v,
                s.selected_blocks,
                s.query_ends,
                cache=c,
                scale=attention.scale,
                block_size=block_size,
                causal=True,
                mask=None,
                mask_factory=lambda: attention.indexer.build_mask(s),
                allow_sparse_decode=True,
            )
        else:
            output = outs[i : i + 1]
        output = output.transpose(0, 2, 1, 3).reshape(1, width, -1)
        out[b] = fwd._linear(attention.o_proj, output * mx.sigmoid(gate))


def _all_split_into_pairs(attention: Any, caches: list, width: int) -> bool:
    """Whether ``_qsa_attention`` cuts every row's window into ordered pairs (the window reaches the sparse
    start): each pair then projects itself, so a projection shared over the whole window would serve nobody."""
    indexer = attention.indexer
    sparse_start = (int(indexer.block_topk) + 1) * int(indexer.compress_ratio)
    past = [getattr(c, "index_offset", getattr(c, "offset", 0)) for c in caches]
    return all(
        not isinstance(p, mx.array) and int(p) + width >= sparse_start for p in past
    )


def _row_batches(widths: list, positions: list) -> list[list[int]]:
    """The rows of a step as the batches ``qsa_rows`` can serve whole: one window width, one form of positions (a
    picture row's three axes would keep its whole batch off the plans), and at the planned widths no more rows
    than the score kernel has banks, split evenly past that."""
    groups: dict[tuple, list[int]] = {}
    for b, (width, pos) in enumerate(zip(widths, positions, strict=True)):
        groups.setdefault((width, getattr(pos, "ndim", 2) == 2), []).append(b)
    batches = []
    for (width, _), rows in groups.items():
        parts = -(-len(rows) // _MAX_PLANNED_ROWS) if width <= 2 else 1
        batches += [
            rows[len(rows) * i // parts : len(rows) * (i + 1) // parts]
            for i in range(parts)
        ]
    return batches


def _qsa_rows_by_batch(
    fwd: Any,
    attention: Any,
    batches: list,
    windows: list,
    caches: list,
    positions: list,
    masks: list,
) -> list:
    """``qsa_rows`` once per batch of ``_row_batches``, the outputs back in row order. The rows' caches are
    separate, so the order they are served in does not matter; a batch of one row takes the per-row call."""
    if len({w.shape[1] for w in windows}) > 1:
        for rows in batches:
            (_C_QSA_WIDTH_GROUPS if len(rows) > 1 else _C_QSA_LONE_ROWS)[0] += 1
    out: list = [None] * len(windows)
    for rows in batches:
        width = windows[rows[0]].shape[1]
        parts = qsa_rows(
            fwd,
            attention,
            mx.concatenate([windows[b] for b in rows], axis=1),
            [(i * width, (i + 1) * width) for i in range(len(rows))],
            [caches[b] for b in rows],
            [positions[b] for b in rows],
            [masks[b] for b in rows],
        )
        for b, part in zip(rows, parts, strict=True):
            out[b] = part
    return out


def qsa_rows(
    fwd: Any,
    attention: Any,
    mixed: mx.array,
    spans: list,
    caches: list,
    positions: list,
    masks: list,
) -> list:
    """Each row's ``_qsa_attention`` over its window of ``mixed`` [1, N, D].

    When every row has the same window width (two or more positions), the indexer and q/k/v
    projections run once with the rows as the batch axis ([B, w, D]): the verifier's projection
    keeps the solo call's per-window arithmetic (same window width, the batch only offsets the
    rows), so each row's slice holds its solo bits, and each row's call takes its slice instead of
    projecting its window again; attention and the output projection stay per row. Rows of mixed
    widths, picture rows and rows past the score kernel's banks run as several such batches
    (``_row_batches``). A narrower slice the verifier projects itself (an
    ordered-pair split) keeps the per-row projection, so windows wider than two that every row
    splits that way share none.

    Uniform width-1 rows (the decode step) additionally hoist the q/k norm + MRoPE tail out of the
    per-row ``_prepare_projected_qkv`` calls into one batched plan per layer
    (``_rows_tail``: rms_norm over the stacked rows + one rope kernel), shadowing the method with a
    per-row closure while the loop runs; every other line of the row stays the base call.

    Width-1 and width-2 rows past the indexer's dense budget additionally hoist the block
    selection out of the per-row ``select_from_projected`` calls into one plan
    (``_rows_selection``: one per-slot score launch + one select for every sparse row), shadowing
    the indexer's method with a per-row closure while the loop runs; a width-2 row the dense path
    discards skips its scored selection entirely (the base flow scores it and throws it away).

    A planned batch's sparse rows additionally hoist the attend out of the per-row dispatch calls
    into chunked launches (``_attend_collected``: qsa_attn_slots.attend_slots reads each row's own
    cache through named pointers, then each row's two epilogue lines run as the base flow's); a row
    the plan discards hands back to the base flow, and a batch the kernel declines keeps the
    per-row dispatch on the collected artifacts."""
    windows = [mixed[:, s:e] for s, e in spans]
    widths = {e - s for s, e in spans}
    batches = _row_batches([e - s for s, e in spans], positions)
    if len(batches) > 1:
        return _qsa_rows_by_batch(
            fwd, attention, batches, windows, caches, positions, masks
        )
    if len(spans) < 2 or (
        min(widths) > 2 and _all_split_into_pairs(attention, caches, max(widths))
    ):
        if len(spans) > 1:
            fallbacks.record(
                "qwen4_qsa_unplanned", f"{len(spans)} rows, width {max(widths)}"
            )
        return [
            fwd._qsa_attention(attention, w, c, p, m)
            for w, c, p, m in zip(windows, caches, positions, masks, strict=True)
        ]
    width = widths.pop()
    batched = mixed.reshape(len(spans), width, mixed.shape[-1])
    index_proj = attention.indexer.index_qk_proj
    qkv = (attention.q_proj, attention.k_proj, attention.v_proj)
    packed_index = fwd._linear(index_proj, batched)
    packed_qkv = fwd._linears(qkv, batched)
    current: dict = {}

    def linear(lin, x):
        got = current.get("row")
        if got is not None and x is got[0] and lin is index_proj:
            return packed_index[got[1] : got[1] + 1]
        return type(fwd)._linear(fwd, lin, x)

    def linears(lins, x):
        got = current.get("row")
        if (
            got is not None
            and x is got[0]
            and len(lins) == 3
            and all(a is b for a, b in zip(lins, qkv, strict=True))
        ):
            return tuple(p[got[1] : got[1] + 1] for p in packed_qkv)
        return type(fwd)._linears(fwd, lins, x)

    out = [None] * len(spans)
    fwd._linear, fwd._linears = linear, linears
    tail = None
    sel = None
    slots = False
    collected: list = []
    try:
        # inside the try: a plan that raises must not leave the projections shadowed
        tail = _rows_tail(
            attention, packed_qkv, positions, masks, caches, width, current
        )
        if tail is not None:
            attention._prepare_projected_qkv = tail
        sel = _rows_selection(
            attention, packed_index, caches, positions, masks, width, current
        )
        if sel is not None:
            attention.indexer.select_from_projected = sel
            slots = _slots_gate(attention)
            (_SLOTS_ON if slots else _SLOTS_OFF)[0] += 1
        for b, (w, c, p, m) in enumerate(
            zip(windows, caches, positions, masks, strict=True)
        ):
            current["row"] = (w, b)
            if slots:
                # a planned batch: the shadow's answer is a pure lookup (pass 1 ran every prep),
                # so classifying the row costs nothing. A dense row hands back to the base flow;
                # a sparse row runs _qsa_attention's sparse decode lines inline -- the same calls
                # in the same order -- and joins the batched attend.
                projected = fwd._linear(attention.indexer.index_qk_proj, w)
                selection = attention.indexer.select_from_projected(projected, c, p)
                if selection is None or (
                    selection.key_len // attention.indexer.compress_ratio
                    <= attention.indexer.block_topk
                ):
                    out[b] = fwd._qsa_attention(attention, w, c, p, m)
                    continue
                q_proj, keys, values = fwd._linears(
                    (attention.q_proj, attention.k_proj, attention.v_proj), w
                )
                queries, keys, values, gate, _ = attention._prepare_projected_qkv(
                    q_proj, keys, values, c, p, None, None
                )
                collected.append((b, c, queries, keys, values, gate, selection))
            else:
                out[b] = fwd._qsa_attention(attention, w, c, p, m)
        if collected:
            _attend_collected(attention, fwd, out, collected, width)
    finally:
        del fwd._linear, fwd._linears
        if tail is not None:
            del attention._prepare_projected_qkv
        if sel is not None:
            del attention.indexer.select_from_projected
    return out


class _RowsCache:
    """The per-layer PLE states (``[2]`` short-conv window, ``[3]`` token history) of several rows seen as one batch cache:
    reads stack the rows' one-row states, ``update_window`` hands each row its own slice of the batched source."""

    def __init__(self, caches: list):
        self.caches = caches

    def __getitem__(self, index: int):
        got = [c[index] for c in self.caches]
        if any(g is None for g in got):
            return None
        return mx.concatenate(got, axis=0)

    def update_window(self, index: int, source: mx.array, width: int):
        for b, cache in enumerate(self.caches):
            cache.update_window(index, source[b : b + 1], width)


def ple_rows(
    fwd: Any,
    module: Any,
    stream: mx.array,
    tokens: list,
    caches: list,
    spans: list,
    masks: list,
) -> mx.array:
    """``fwd._ple`` of every row's window in ``stream`` [1, N, D]; returns [1, N, D].

    Rows of one token each (plain decode) run the layer once with the rows as the batch axis ([B, 1, D]): the
    n-gram hashing, table lookup, projections, gate and short conv are row-wise, so one launch set serves every row
    where the per-row call cost ~135 dispatches each. Each row's states are read and written on its own cache.
    Windows wider than one token, masked rows, or rows whose states are not all present take the per-row call."""
    per_row = (
        len(spans) < 2
        or any(e - s != 1 for s, e in spans)
        or any(m is not None for m in masks)
        or len({c[2] is None for c in caches}) != 1
        or len({c[3] is None for c in caches}) != 1
    )
    if per_row:
        return mx.concatenate(
            [
                fwd._ple(module, stream[:, s:e], tokens[b], caches[b], masks[b])
                for b, (s, e) in enumerate(spans)
            ],
            axis=1,
        )
    rows = len(spans)
    out: mx.array = fwd._ple(
        module,
        stream.reshape(rows, 1, stream.shape[-1]),
        mx.concatenate(tokens, axis=0),
        _RowsCache(caches),
        None,
    )
    return out.reshape(1, rows, stream.shape[-1])


# One packed row's HC + MoE kernels of a layer are a fixed graph: after one eager call (which validates the kernels) the
# layer's segment runs under mx.compile, so a step replays it instead of rebuilding ~10 graph nodes per kernel in Python.
_SEGMENTS = (
    "_yunshu_segments"  # module_cache slot of a layer: its compiled bodies by shape
)


def forget_segments(model) -> None:
    """Drop the segment bodies of one model's layers when its engine stops: a body closes over its layer, so the pair
    is a cycle that would hold the weights until a garbage collection."""
    module_cache.drop(model, _SEGMENTS)


def _segment(owner, key, factory, args, counts):
    """``factory()(*args)`` -> tuple of arrays or None (declined): eager on the first call, ``mx.compile``d from the second,
    eager for good when the body declines or cannot be traced. ``counts`` = (hc calls, moe calls, packed rows) the body makes."""
    table = module_cache.get(owner, _SEGMENTS)
    if table is None:
        table = module_cache.put(owner, _SEGMENTS, {})
    entry = table.get(key)
    if entry is None:
        body = factory()
        out = body(*args)
        table[key] = ["warm", body]
        if out is None:
            table[key][0] = "eager"
            fallbacks.record("qwen4_segment_eager", f"{key[0]} segment declined")
        return out
    state, fn = entry
    if state == "eager":
        return fn(*args)
    if state == "warm":
        try:
            compiled = mx.compile(fn)
            out = compiled(*args)  # traces: the body's own counters ran once
        except Exception as exc:  # noqa: BLE001 - an untraceable body keeps the eager path
            logger.info(
                "qwen4 oMLX segment stays eager (%s: %s)", type(exc).__name__, exc
            )
            fallbacks.record("qwen4_segment_eager", f"{type(exc).__name__}: {exc}")
            entry[0] = "eager"
            return fn(*args)
        entry[0], entry[1] = "compiled", compiled
        return out
    rows = counts[2]
    for _ in range(counts[0]):
        _HC_CELL[0] += 1
        COUNTERS.hc(rows)
    for _ in range(counts[1]):
        if rows == 1:
            _MOE_CELL[0] += 1
            COUNTERS.moe_one_row()
        else:
            _MOE_WINDOW_CELL[0] += 1
            COUNTERS.window_moe(rows)
    return fn(*args)


def _mlp_segment(omlx_hc, layer, block, hn, branch, inject):
    """(hn2, inject2, routed output) of one layer's MLP hyper-connection and MoE on the oMLX kernels, or None."""
    got = omlx_hc(layer.mlp_hyper_connection, hn, ("plain", (branch,), inject))
    if got is None:
        return None
    mixed, hn2, inject2 = got
    fused = block.fused(mixed)
    if fused is None or fused[0] != "plain" or len(fused[1]) != 1:
        return None
    return hn2, inject2, fused[1][0]


def fused_chain_forward(
    lm: Any, tokens: list, caches: list, capture_ids=(), media: list | None = None
):
    """The layer loop of ``tf_hc_forward._tf_model`` over several rows' windows.

    HC norm / project and the router + experts run once over all packed rows (the kernels' rows are
    independent, bit-equal at any row count); the sequence mixers and PLE run per row on that row's
    cache with the row's own mask and positions. A one-row call is ``_tf_model`` itself, so a row's
    window gives the bits of ``speculative_verify_hidden`` alone."""
    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as tfh
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import hc as tf_hc

    engagement.count("qwen4_fused_hc")  # once per packed step
    ql = qwen4_first_module("language")
    assert ql is not None
    fwd = getattr(lm, "_yunshu_qwen4_verifier", ql._QWEN4_BATCH_INVARIANT_FORWARD)
    model = lm.model
    streams = model.args.hc_count
    widths = [int(t.shape[1]) for t in tokens]
    spans = window_spans(widths)
    total = spans[-1][1]
    positions, transactions = _prepare(lm, tokens, caches, media)
    try:
        ids = mx.concatenate(tokens, axis=1)
        hidden = mx.tile(model.embed_tokens(ids), (1, 1, streams))
        width = hidden.shape[-1]
        dims = width // streams
        fa_masks, ssm_masks = [], []
        for (s, e), cache in zip(spans, caches, strict=True):
            fa_masks.append(
                ql._create_qwen3_5_attention_mask(hidden[:, s:e], cache[model.fa_idx])
            )
            ssm_masks.append(
                ql._create_qwen3_5_ssm_mask(hidden[:, s:e], cache[model.ssm_idx])
            )

        def norm(h, pending=None):
            if pending is None:
                return tf_hc.hc_norm(h, streams=streams, write_back="none")
            kind, branch, inject = pending
            return tf_hc.hc_norm(
                h, streams=streams, write_back=kind, branch=branch, inject=inject
            )

        def project(hn, ssp, module):
            plan = tfh._plan(module)
            return tf_hc.hc_project(
                hn,
                ssp,
                plan["down"],
                plan["up"],
                plan["scale"],
                eps=plan["eps"],
                streams=plan["streams"],
                low=plan["low"],
            )

        h = hidden.reshape(total, width)
        pending = None
        capture = set(capture_ids)
        # packed decode/verify rows on the oMLX HC (decode_hc: 2 launches per hyper-connection) for 1..6 rows
        # (the kernel's row cap); 7..8 rows and prefill keep the current three-launch HC.
        omlx_decode = _omlx()

        omlx_decode.refresh_enabled()
        use_omlx = omlx_decode.hc_rows_eligible(total) and omlx_decode.enabled()

        def omlx_hc(module, rows_h, write):
            """decode_hc on the single row, or None (declined and counted in decode_hc). ``write`` is the pending
            (kind, (branch,), inject) of a plain write, or None. Returns (mixed, written, inject) shaped per row."""
            if write is None:
                got = omlx_decode.decode_hc(module, rows_h.reshape(1, total, width))
            else:
                _, (branch,), gate = write
                got = omlx_decode.decode_hc(
                    module,
                    rows_h.reshape(1, total, width),
                    write=(
                        branch.reshape(1, total, dims),
                        gate[:total].reshape(1, total, streams),
                    ),
                )
            if not isinstance(got, tuple) or len(got) != 3:
                return None  # no inject gates on this module: keep the current path
            mixed, written, inject = got
            return (
                mixed.reshape(total, dims),
                written.reshape(total, width),
                inject.reshape(total, streams),
            )

        from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash

        next_mix = qwen4_dflash.reduction_of(model) == "next_layer_mix"
        packed_gdn = getattr(fwd, "_gated_delta_rows", None) if len(spans) > 1 else None
        features: list = []
        blocks = layer_mlps(lm).current(model.layers)
        for index, (layer, block) in enumerate(zip(model.layers, blocks, strict=True)):
            got = None
            if (
                use_omlx
                and "ple" not in layer
                and (pending is None or pending[0] == "plain")
            ):
                if True:
                    got = _segment(
                        layer,
                        ("a", pending is None, total),
                        lambda layer=layer, first=pending is None: (
                            lambda *a: omlx_hc(
                                layer.attn_hyper_connection,
                                a[0],
                                None if first else ("plain", (a[1],), a[2]),
                            )
                        ),
                        (h,) if pending is None else (h, pending[1][0], pending[2]),
                        (1, 0, total),
                    )
            if got is not None:
                mixed, hn, inject = got
                mixed = mixed.reshape(1, total, dims)
            else:
                hn, ssp = norm(h, pending)
                if "ple" in layer:
                    stream = hn.reshape(1, total, width)
                    masks = ssm_masks if layer.is_linear else fa_masks
                    add = ple_rows(
                        fwd,
                        layer.ple,
                        stream,
                        tokens,
                        [caches[b][index] for b in range(len(caches))],
                        spans,
                        masks,
                    )
                    hn = (stream + add).reshape(total, width)
                    _, ssp = norm(hn)
                mixed, inject = project(hn, ssp, layer.attn_hyper_connection)
                mixed = mixed.reshape(1, total, dims)
            if next_mix and (index - 1) in capture:
                # the mix this layer's mixer reads from the previous layer's output
                features.append(mixed)
            if layer.is_linear and packed_gdn is not None:
                # one projection pass over every row's window (row-exact tiles)
                branch = packed_gdn(
                    layer.linear_attn,
                    mixed,
                    spans,
                    ssm_masks,
                    [c[index] for c in caches],
                )
            else:
                if layer.is_linear:
                    parts = [
                        fwd._gated_delta(
                            layer.linear_attn,
                            mixed[:, s:e],
                            ssm_masks[b],
                            caches[b][index],
                        )
                        for b, (s, e) in enumerate(spans)
                    ]
                else:
                    parts = qsa_rows(
                        fwd,
                        layer.self_attn,
                        mixed,
                        spans,
                        [c[index] for c in caches],
                        positions,
                        fa_masks,
                    )
                branch = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
            attn_write = ("plain", (branch.reshape(total, dims),), inject)
            both = None
            if use_omlx and "ple" not in layer:
                # the layer's MLP hyper-connection and routed MoE: one compiled segment (None: a path declined)
                both = _segment(
                    layer,
                    ("b", total),
                    lambda layer=layer, block=block: (
                        lambda *a: _mlp_segment(omlx_hc, layer, block, *a)
                    ),
                    (hn, attn_write[1][0], inject),
                    (1, 1, total),
                )
            if both is not None:
                hn2, inject2, y = both
                fused = ("plain", (y,))
            else:
                got = (
                    omlx_hc(layer.mlp_hyper_connection, hn, attn_write)
                    if use_omlx
                    else None
                )
                if got is not None:
                    mixed, hn2, inject2 = got
                else:
                    hn2, ssp2 = norm(hn, attn_write)
                    mixed, inject2 = project(hn2, ssp2, layer.mlp_hyper_connection)
                fused = block.fused(mixed)
                if fused is None:
                    branch2 = block.verified(fwd, mixed.reshape(1, total, dims))
                    fused = ("plain", (branch2.reshape(total, dims),))
            h = hn2
            pending = (fused[0], fused[1], inject2)
            if not next_mix and index in capture:
                committed, _ = norm(h, pending)
                features.append(
                    committed.reshape(1, total, streams, dims).mean(axis=-2)
                )
            mx.async_eval(h, *fused[1])
        hn, _ = norm(h, pending)
        hn = hn.reshape(1, total, width)
        out = [
            (hn[:, s:e], transaction)
            for (s, e), transaction in zip(spans, transactions, strict=True)
        ]
        if not capture_ids:
            return [(hid, [], transaction) for hid, transaction in out]
        return [
            (hid, [f[:, s:e] for f in features], transaction)
            for (hid, transaction), (s, e) in zip(out, spans, strict=True)
        ]
    except BaseException:
        for transaction in transactions:
            abort_window(transaction)
        raise


def abort_window(transaction: Any) -> None:
    """Undo a window. A plan that raised after recording its positions left the K/V where it was, so the
    transaction trims nothing: the indexer is cut to the K/V here."""
    transaction.abort()
    for cache in getattr(transaction, "caches", ()):
        if getattr(cache, "_index_offset", 0) > getattr(cache, "offset", 0):
            cache.trim(0)


def _count_index_drift(caches: Any) -> None:
    """A production signal for an indexer that stops following its K/V (host integers, nothing is evaluated): after a
    window's forward the two have the same length."""
    for cache in caches:
        length = getattr(cache, "_index_offset", None)
        if length:
            if length != cache.offset:
                fallbacks.record(
                    "qsa_index_drift", f"index {length} keys for {cache.offset} of K/V"
                )
            return


def commit_whole_window(transaction: Any) -> bool:
    """Keep every position of an open speculative transaction without the generic checks; False (nothing changed) when
    the transaction holds anything but plain temporal caches.

    ``SpeculativeCacheTransaction.commit`` validates every cache's records, rebuilds the length list and re-selects each
    state per cache per row; a plain decode step keeps the whole one-token window, where the selection is the record's
    final state (or the window's last slice) and the append-only caches trim nothing. This does exactly that and no
    more, so a row's commit costs a few dict reads per recurrent layer instead of ~25 Python calls."""
    if not transaction.active or transaction._rotating:
        return False
    total = int(transaction.length)
    entries = transaction._entries
    for cache, generation in entries:
        spec = getattr(cache, "_speculation", None)
        if (
            not isinstance(spec, dict)
            or spec.get("generation") != generation
            or "records" not in spec
            or spec.get("length") != total
            or not hasattr(cache, "_restore_speculative_metadata")
            or any(
                record[0] not in ("states", "window")
                for record in spec["records"].values()
            )
        ):
            return False
    lengths = [total]
    for cache, _ in entries:
        spec = cache._speculation
        for index, record in spec["records"].items():
            if record[0] == "states":
                cache.cache[index] = record[2]
            else:
                cache.cache[index] = mx.contiguous(
                    record[1][:, total : total + record[2]]
                )
        cache._restore_speculative_metadata(lengths, spec["initial_metadata"])
        cache._speculation = None
    transaction._active = False
    return True


def _abort_all(transactions: list) -> None:
    for transaction in transactions:
        abort_window(transaction)


def _row_verify(lm: Any, t, cache, medium, capture_ids=()):
    """One row's window with explicit positions (the model's ``_speculative_verify`` with the row's own
    mRoPE offset instead of the process-global one). Returns (hidden, features or [], transaction)."""
    positions, (transaction,) = _prepare(lm, [t], [cache], [medium])
    try:
        if capture_ids:
            from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash

            out, hidden = qwen4_dflash.capture_forward(
                lm,
                t,
                cache,
                list(capture_ids),
                position_ids=positions[0],
                skip_logits=True,
            )
            return hidden, list(out.hidden_states), transaction
        ql = qwen4_first_module("language")
        assert ql is not None
        out = getattr(lm, "_yunshu_qwen4_verifier", ql._QWEN4_BATCH_INVARIANT_FORWARD)(
            lm, t, cache=cache, position_ids=positions[0], skip_logits=True
        )
        return out.hidden_states[-1], [], transaction
    except BaseException:
        abort_window(transaction)
        raise


def chain_forward(
    lm: Any,
    tokens: list,
    caches: list,
    media: list | None = None,
    capture_ids=(),
):
    """The one dispatch point of a Flash-Next verify window: windows ``tokens`` (each ``[1, w]``) of independent
    rows through the target. Returns ``[(HC state [1, w, hc * D], [feature [1, w, D] per capture layer], transaction)]``
    in row order (features are ``[]`` without ``capture_ids``); the caller commits each transaction with the
    kept length or aborts it. Three bit plans, chosen here and nowhere else: the fused-kernel loop when the pack's
    HC weights and the device allow it (the arithmetic of ``speculative_verify_hidden``; a DFlash chain's capture
    included); else, with capture or media rows, each row on its own cache through the upstream verifier
    (``_row_verify`` / ``speculative_verify_dflash_hidden``); else the upstream layer loop with shared dense
    projections (``native_chain.native_chain_forward``). A row's bits are the same whichever rows share the call."""
    from yunshu_engine.arch.qwen4.native_chain import native_chain_forward

    check_rows(tokens, caches, "chain forward")
    if capture_ids:
        if _fused_ready(lm, _compute_dtype(lm)):
            if sum(int(t.shape[1]) for t in tokens) > PACK_ROWS:
                raise ValueError("fused pack is limited to PACK_ROWS positions")
            return fused_chain_forward(lm, tokens, caches, capture_ids, media)
        _note_unfused(lm, _compute_dtype(lm))
        out = []
        try:
            for b, (t, c) in enumerate(zip(tokens, caches, strict=True)):
                if media and media[b] != (0, False):
                    row = _row_verify(lm, t, c, media[b], capture_ids)
                else:
                    features, hidden, transaction = lm.speculative_verify_dflash_hidden(
                        t, c, list(capture_ids)
                    )
                    row = (hidden, features, transaction)
                out.append(row)
        except BaseException:
            _abort_all([got[2] for got in out])
            raise
        return out
    if any(
        t.ndim != 2 or t.shape[0] != 1 or not 1 <= t.shape[1] <= PACK_ROWS
        for t in tokens
    ):
        raise ValueError("chain forward takes 1..PACK_ROWS positions per row")
    if sum(int(t.shape[1]) for t in tokens) > DRIVER_MAX_ROWS:
        raise ValueError("chain forward exceeds the shared node budget")
    if _fused_ready(lm, _compute_dtype(lm)):
        return fused_chain_forward(lm, tokens, caches, (), media)
    _note_unfused(lm, _compute_dtype(lm))
    if media and any(m != (0, False) for m in media):
        rows = []
        try:
            for b, (t, c) in enumerate(zip(tokens, caches, strict=True)):
                rows.append(_row_verify(lm, t, c, media[b]))
        except BaseException:
            _abort_all([transaction for _, _, transaction in rows])
            raise
        return rows
    native = type(
        getattr(
            lm,
            "_yunshu_qwen4_verifier",
            cast(Any, qwen4_first_module("language"))._QWEN4_BATCH_INVARIANT_FORWARD,
        )
    )
    return [
        (hidden, [], transaction)
        for hidden, transaction in native_chain_forward(
            lm, tokens, caches, native=native
        )
    ]


def forward_packs(
    batch: Any, lens: list[int], tokens: mx.array, capture_ids=()
) -> list:
    """Every row's window (``lens[b]`` tokens back to back in ``tokens``) through the target in packs of at most
    ``PACK_ROWS`` positions: ``chain_forward``'s result per row. A pack that fails rolls back every window the
    earlier packs opened."""
    if len(lens) != len(batch.rows) or max(lens) > PACK_ROWS:
        raise ValueError("Flash-Next decode window is at most PACK_ROWS positions")
    starts = [s for s, _ in window_spans(lens)]
    results: list = [None] * len(lens)
    try:
        for pack in FlashNextBatch.packs(batch, lens):
            out = chain_forward(
                batch.lm,
                [tokens[starts[b] : starts[b] + lens[b]][None] for b in pack],
                [batch.rows[b].cache for b in pack],
                [media_of(batch.rows[b]) for b in pack],
                capture_ids,
            )
            for b, got in zip(pack, out, strict=True):
                results[b] = got
    except BaseException:
        for got in results:
            if got is not None:
                abort_window(got[2])
        raise
    return results


class FlashNextBatch(DecodeSet):
    """The decoding rows of one Flash-Next target: every row on its own caches (``join`` / ``leave`` /
    ``arrays`` / ``cut_out`` are the decode set's; the caches stay on the row)."""

    omlx_decode = True  # its steps are what kernels/omlx_counters.py judges

    def __init__(self, language_model: Any, kv_format: str = "bf16"):
        if kv_format != "bf16":
            raise ValueError(
                f"YUNSHU_KV_PRECISION={kv_format} is not available for Flash-Next on the round driver"
            )
        self.lm = language_model
        self.kv_format = kv_format
        self.rows: list = []

    def _row_arrays(self, row: Any) -> list:
        return cache_arrays(row.cache)

    def packs(self, lens: list[int]) -> list[list[int]]:
        """Row indices per fused pack (at most ``PACK_ROWS`` window positions each)."""
        out: list[list[int]] = [[]]
        used = 0
        for b, w in enumerate(lens):
            if used + w > PACK_ROWS and out[-1]:
                out.append([])
                used = 0
            out[-1].append(b)
            used += w
        return out

    def forward(self, lens: list[int], tokens: mx.array) -> mx.array:
        """Every row's window (``lens[b]`` tokens back to back in ``tokens`` [N] int32, which may still be
        a lazy graph) through the target; returns the HC states ``[N, hc * D]`` in the same order. KV, QSA
        indexer, PLE history and GDN state advance optimistically; ``commit`` keeps ``used[b]`` positions."""
        lens = [int(n) for n in lens]
        results = forward_packs(self, lens, tokens)
        for row, got in zip(self.rows, results, strict=True):
            self.hold(row, got[2])
        parts = [got[0][0] for got in results]
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)

    def drop_open(self) -> None:
        """Roll the forward back: every row's caches are as before it (a normal finish's layout)."""
        for row in self.rows:
            self.abort_window(row)

    # -- the open window of a row (DecodeSet): the speculative cache transaction ``chain_forward`` opened --------

    def _commit_window(self, row: Any, handle: Any, path: Any) -> None:
        """Keep the first ``len(path)`` window positions of the row (the other caches advance optimistically)."""
        _count_index_drift(row.cache)
        if len(path) != handle.length or not commit_whole_window(handle):
            handle.commit(len(path))
        row.n += len(path)

    def _abort_window(self, row: Any, handle: Any) -> None:
        abort_window(handle)


# ── the native MTP head ──────────────────────────────────────────────────
class _HeadArrays:
    """``head.slots.arrays()`` for the driver's evaluation lists."""

    def __init__(self, head: FlashNextHead):
        self.head = head

    def arrays(self) -> list:
        out: list = []
        for caches in self.head.caches.values():
            out += cache_arrays(caches)
        return out


class FlashNextHead:
    """The checkpoint's native MTP head (``Qwen4ExpMTPDraftModel``) as a per-row drafter.

    Same lifecycle as ``mtp.MTPHead``: every draftable row absorbs each committed position with the
    target's own HC state, so its head cache is the same whether or not it drafted. The head reads
    ``(embed(token[p + 1]), hc_state[p])`` and returns the next HC state; the draft is the greedy token of
    the mixed state through the target's head. Drafts only decide how much a step can commit."""

    shared_buffers = False  # each row has its own head cache

    def __init__(self, drafter: Any, language_model: Any, logits_fn):
        self.drafter = drafter
        self.lm = language_model
        self.embed = language_model.model.embed_tokens
        self.logits = logits_fn
        self.caches: dict[
            int, list
        ] = {}  # id(row) -> its head cache (rows in the decode batch)
        self.rows: list = []
        self.slots = _HeadArrays(self)
        # rows x window one fused-kernel pack holds (the driver caps copy runs by it)
        self.pack_rows = PACK_ROWS

    @property
    def vocab(self):
        """The lane's reduced-vocabulary greedy readout (draft_vocab.py), when the engine installed one."""
        return getattr(self.drafter, "_draft_vocab", None)

    def make_cache(self) -> list:
        # SPEC-27 lever (f): the row's head caches append through the segmented tail —
        # the head lane's per-step trim to the landed position otherwise lowers capacity
        # to the logical length and every draft step re-copies the whole cache.
        from yunshu_engine.arch.qwen4.kernels.qsa_index_capacity import (
            flag_head_segments,
        )

        return flag_head_segments(cast(list, self.drafter.make_cache()))

    def flag_restored(self, caches: list) -> list:
        """Re-flag restored head caches for the segmented-first append (SPEC-27 lever f: the
        driver's APC warm-restore path hands back fresh objects, and the head lane's per-step
        trim would otherwise re-copy the whole cache on every draft step). The driver reaches
        this through the head seam — round_driver itself carries no family import."""
        from yunshu_engine.arch.qwen4.kernels.qsa_index_capacity import (
            flag_head_segments,
        )

        return flag_head_segments(caches)

    def _greedy(self, mixed: mx.array, single: bool) -> mx.array:
        """Greedy token ids [R] (int32) of mixed head states ``[R, D]``: the reduced vocabulary when one row drafts
        (it is kept for one request), else the full head."""
        vocab = self.vocab
        if vocab is not None and single:
            return cast(mx.array, vocab.argmax(mixed).astype(mx.int32))
        return mx.argmax(self._mix_logits(mixed), axis=-1).astype(mx.int32)

    def _mix_logits(self, mixed: mx.array) -> mx.array:
        """Logits of the head's mixed output ``[R, D]``."""
        return head_logits(self.lm, mixed)

    def readout(self, hidden: mx.array, single: bool = False) -> mx.array:
        """Greedy token ids [R] (int32) of head HC states ``hidden`` [R, hc * D]."""
        mixed = self.drafter.hyper_connection_mixer(hidden[None])[0]
        return self._greedy(mixed, single)

    def _step(
        self,
        cache: list,
        tokens: mx.array,
        hidden: mx.array,
        delta: int = 0,
        positions: mx.array | None = None,
    ):
        """One row's ``tokens`` [1, T] with HC states ``hidden`` [1, T, hc * D] on ``cache``, positions
        continuing the head cache (plus a media row's rope delta, or the prompt chunk's own temporal mRoPE
        positions ``[1, T]``). Returns (mixed [1, T, D], next HC state [1, T, hc * D])."""
        d = self.drafter
        d._next_position = int(cache[0].offset) + int(delta)
        embedded = self.embed(tokens.astype(mx.int32))
        if positions is None:
            return d._forward_hidden(
                embedded, hidden.astype(embedded.dtype), tokens, cache
            )
        d._position_ids = lambda length=1: positions  # type: ignore[method-assign]
        try:
            return d._forward_hidden(
                embedded, hidden.astype(embedded.dtype), tokens, cache
            )
        finally:
            del d._position_ids

    def _fused_ok(self) -> bool:
        """The head's HC modules and the device take the fused HC / MoE kernels (decided once)."""
        ok = getattr(self, "_fused", None)
        if ok is None:
            from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as tfh

            d = self.drafter
            layer = d.layers[0] if len(d.layers) == 1 else None
            ok = bool(
                layer is not None
                and not layer.is_linear
                and "ple" not in layer
                and _fused_ready(self.lm, _compute_dtype(self.lm))
                and all(
                    tfh._plan(m) is not None
                    for m in (
                        layer.attn_hyper_connection,
                        layer.mlp_hyper_connection,
                        d.hyper_connection_mixer,
                    )
                )
            )
            self._fused = ok
        return ok

    def _fused_steps(
        self, caches: list, tokens: mx.array, hidden: mx.array, deltas: list
    ) -> tuple[mx.array, mx.array]:
        """``_step`` of every row at once (``tokens`` [B, T], ``hidden`` [B, T, hc * D], row ``b`` on
        ``caches[b]`` at positions ``offset + deltas[b] + 0..T-1``) on the fused HC / router + expert
        kernels: input fusion, HC, MoE and the output mixer run once over all rows, attention per row
        on its own cache. Returns (mixed [B, T, D], next HC state [B, T, hc * D]). The draft numerics
        differ from the upstream layer in the last bf16 bits; drafts only decide how much a step
        commits, so emitted tokens do not change."""
        from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as tfh
        from yunshu_engine.arch.qwen4.kernels.tf_flash_next import hc as tf_hc

        omlx_decode = _omlx()
        ql = qwen4_first_module("language")
        assert ql is not None
        fwd = getattr(
            self.lm, "_yunshu_qwen4_verifier", ql._QWEN4_BATCH_INVARIANT_FORWARD
        )
        d = self.drafter
        layer = d.layers[0]
        streams = int(d.args.hc_count)
        rows, width = int(tokens.shape[0]), int(tokens.shape[1])
        total = rows * width
        embedded = self.embed(tokens.astype(mx.int32))
        fused_in = d.fuse_inputs(embedded, hidden.astype(embedded.dtype))
        wide = int(fused_in.shape[-1])
        dims = wide // streams
        h = fused_in.reshape(total, wide)

        def project(hn, ssp, module):
            plan = tfh._plan(module)
            return tf_hc.hc_project(
                hn,
                ssp,
                plan["down"],
                plan["up"],
                plan["scale"],
                eps=plan["eps"],
                streams=plan["streams"],
                low=plan["low"],
            )

        spans = [(b * width, (b + 1) * width) for b in range(rows)]
        positions, masks = [], []
        for b, cache in enumerate(caches):
            start = int(cache[0].offset) + int(deltas[b])
            positions.append((start + mx.arange(width, dtype=mx.int32))[None])
            masks.append(
                ql._create_qwen3_5_attention_mask(fused_in[b : b + 1], cache[0])
            )
        # one draft token (the chain's step): the oMLX two-launch HC for the three hyper-connections of the head
        # (``hc_one``: None when declined, counted inside decode_hc; the engine's own HC runs then)
        omlx_decode.refresh_enabled()
        one = total == 1 and omlx_decode.enabled()

        def hc_one(module, hidden_in, write):
            if not one:
                return None
            if write is None:
                got = omlx_decode.decode_hc(
                    module, hidden_in.reshape(1, 1, -1), draft=True
                )
            else:
                branch_in, gate = write
                got = omlx_decode.decode_hc(
                    module,
                    hidden_in.reshape(1, 1, -1),
                    write=(
                        branch_in.reshape(1, 1, dims),
                        gate[:1].reshape(1, 1, streams),
                    ),
                    draft=True,
                )
            return got if isinstance(got, tuple) else None

        got = hc_one(layer.attn_hyper_connection, h, None)
        if got is not None and len(got) == 3:
            mixed, hn, inject = got
            mixed = mixed.reshape(1, dims)
            hn = hn.reshape(total, wide)
        else:
            hn, ssp = tf_hc.hc_norm(h, streams=streams, write_back="none")
            mixed, inject = project(hn, ssp, layer.attn_hyper_connection)
        parts = qsa_rows(
            fwd,
            layer.self_attn,
            mixed.reshape(1, total, dims),
            spans,
            [c[0] for c in caches],
            positions,
            masks,
        )
        branch = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        got = hc_one(layer.mlp_hyper_connection, hn, (branch, inject))
        if got is not None and len(got) == 3:
            mixed2, hn2, inject2 = got
            mixed2 = mixed2.reshape(total, dims)
            hn2 = hn2.reshape(total, wide)
        else:
            hn2, ssp2 = tf_hc.hc_norm(
                hn,
                streams=streams,
                write_back="plain",
                branch=(branch.reshape(total, dims),),
                inject=inject,
            )
            mixed2, inject2 = project(hn2, ssp2, layer.mlp_hyper_connection)
        moe = tfh._moe(layer.mlp, mixed2)
        if moe is None:
            out = fwd._feed_forward(layer.mlp, mixed2.reshape(1, total, dims))
            moe = ("plain", (out.reshape(total, dims),))
        # the output mixer reads the written state: with the block's branch written inside its norm launch
        got = (
            hc_one(d.hyper_connection_mixer, hn2, (moe[1][0], inject2))
            if moe[0] == "plain"
            else None
        )
        if got is not None and len(got) == 2:
            out_mixed, state = got
            state = state.reshape(total, wide)
        else:
            state, _ = tf_hc.hc_norm(
                hn2, streams=streams, write_back=moe[0], branch=moe[1], inject=inject2
            )
            hn3, ssp3 = tf_hc.hc_norm(state, streams=streams, write_back="none")
            out_mixed, _ = project(hn3, ssp3, d.hyper_connection_mixer)
        return (
            out_mixed.reshape(rows, width, dims),
            state.reshape(rows, width, wide),
        )

    @staticmethod
    def _sync(cache: list, keep: int) -> None:
        """Cut the head cache back to ``keep`` positions (window / chain entries past what landed)."""
        excess = int(cache[0].offset) - keep
        if excess > 0:
            for c in cache:
                c.trim(excess)

    # prompt spans ------------------------------------------------------
    def absorb_prompt(self, rows: list[tuple]) -> list[mx.array]:
        """``rows``: (row state with ``mtp_cache``, next tokens, HC states [n, hc * D]); returns each
        row's head HC state at its last absorbed position ``[hc * D]``."""
        outs = []
        for row, nxt, hid, *rest in rows:
            pos = rest[0][0][None].astype(mx.int32) if rest else None
            _, state = self._step(
                row.mtp_cache, mx.array([nxt], dtype=mx.int32), hid[None], positions=pos
            )
            outs.append(state[0, -1])
        return outs

    # decoding rows -----------------------------------------------------
    def join(self, rows: list) -> None:
        for row in rows:
            row.hslot = id(row)
            row.hn = int(row.mtp_cache[0].offset)
            self.caches[id(row)] = row.mtp_cache
            row.mtp_cache = None
        self.rows.extend(rows)

    def hand_over(self, row: Any, to: Any) -> None:
        """The row's head state goes on in ``to``, the head of another driver of this model."""
        absorbed, row.mtp_cache = row.hn, self.caches[id(row)]
        self.leave([row])
        to.join([row])
        row.hn = absorbed  # the cache may hold more: drafted positions the next step overwrites

    def leave(self, gone: list) -> None:
        ids = {id(r) for r in gone}
        for r in gone:
            self.caches.pop(id(r), None)
            r.hslot = None
        self.rows = [r for r in self.rows if id(r) not in ids]

    def reset(self) -> None:
        """Every row out and nothing kept, also of rows whose join failed half way."""
        self.rows = []
        self.caches.clear()

    def absorb_window(
        self, rows: list, tokens: mx.array, hidden: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Early absorb: the head over every position of the rows' verify windows (``tokens`` [B, T] are
        the target's next tokens, ``hidden`` [B, T, hc * D] its HC states). Keys go to ``hn ..
        hn + T - 1``; once ``used`` is known the caller advances ``hn`` and the rest is overwritten by
        the next window. Returns the head HC states [B, T, hc * D] and the greedy token of each [B, T]."""
        if self._fused_ok():
            caches = [self.caches[id(row)] for row in rows]
            for cache, row in zip(caches, rows, strict=True):
                self._sync(cache, row.hn)
            mixed, state = self._fused_steps(
                caches, tokens, hidden, [row.req.rope_delta for row in rows]
            )
            width = int(tokens.shape[1])
            greedy = self._greedy(
                mixed.reshape(len(rows) * width, -1),
                len(rows) == 1 and len(self.rows) == 1,
            )
            return state, greedy.reshape(len(rows), width)
        states, mixes = [], []
        for b, row in enumerate(rows):
            cache = self.caches[id(row)]
            self._sync(cache, row.hn)
            mixed, state = self._step(
                cache, tokens[b : b + 1], hidden[b : b + 1], row.req.rope_delta
            )
            states.append(state[0])
            mixes.append(mixed[0])
        # one LM-head pass for every row's positions (row-invariant head: a row's logits are its solo bits)
        width = int(tokens.shape[1])
        mixed = mixes[0] if len(mixes) == 1 else mx.concatenate(mixes, axis=0)
        greedy = mx.argmax(self._mix_logits(mixed), axis=-1).astype(mx.int32)
        return mx.stack(states), greedy.reshape(len(rows), width)

    def draft(
        self,
        rows: list,
        heads: mx.array,
        depths: list[int],
        first: mx.array | None = None,
    ) -> list[mx.array]:
        """``heads`` [B, hc * D]: each row's head HC state at its last absorbed position (``first`` [B]
        int32: the greedy token already read out of it). Returns each row's greedy drafts as lazy int32
        arrays; chain entries are written past ``hn`` and cut by the next absorb."""

        def step(j, lrows, hid, tok):
            single = len(lrows) == 1 and len(self.rows) == 1
            if self._fused_ok():
                caches = [self.caches[id(r)] for r in lrows]
                for cache, r in zip(caches, lrows, strict=True):
                    self._sync(cache, r.hn + j - 1)
                mixed, state = self._fused_steps(
                    caches,
                    tok[:, None],
                    hid[:, None],
                    [r.req.rope_delta for r in lrows],
                )
                return state[:, 0], self._greedy(mixed[:, 0], single)
            states, toks = [], []
            for i, r in enumerate(lrows):
                cache = self.caches[id(r)]
                self._sync(cache, r.hn + j - 1)
                mixed, state = self._step(
                    cache,
                    tok[i : i + 1][None],
                    hid[i : i + 1][None],
                    r.req.rope_delta,
                )
                states.append(state[0, 0])
                toks.append(self._greedy(mixed[0], single))
            return mx.stack(states), mx.concatenate(toks)

        return draft_chain(
            rows,
            heads,
            depths,
            first,
            lambda hid, lrows: self.readout(
                hid, len(lrows) == 1 and len(self.rows) == 1
            ),
            step,
        )


__all__ = [
    "FlashNextBatch",
    "FlashNextHead",
    "cache_arrays",
    "chain_forward",
    "is_flash_next",
    "logits",
    "prefill",
]
