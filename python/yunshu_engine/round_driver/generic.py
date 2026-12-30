# Upstream (inspired): Blaizzy/mlx-vlm (MIT) mlx_vlm/generate/ar.py @ 92b31ad308b651a7c1e22d0c58bcdc35c3807750
"""Generic model layer of the round driver: any mlx-vlm language model, on the model's own forward.

The Qwen3.5 layer (``forward.py`` / ``batch.py``) and the Flash-Next layer (``flashnext.py``) pack rows
into their own kernels. This layer has none: prefill runs the model's upstream call per row on the row's
own cache, exactly as the stock mlx-vlm generator prefills a single request (``PromptProcessingBatch``
chunks, then the last prompt token on its own with ``logits_to_keep=1``); decode runs the model's upstream call per
row on the row's own cache (``_forward_rows``), or, where the model's blocks are row-exact, one lockstep call that
shares only the projections and routed gathers (``_forward_lockstep``); there is no ``BatchKVCache`` / left padding
batch. A family's outputs are the model's own forward per row.

What the layer returns to the driver are logits, not hidden states: the driver's ``_draw`` reads them
through ``RoundDriver._logits``, which is the identity here. A prompt span yields ``[1, V]`` only when
it ends the prompt (the first token's distribution), nothing otherwise; a decode step yields ``[N, V]``,
one row per decoding window position. No packed drafter: ``RoundDriver.can_draft`` is False. Row drafters
(``ngram.py``, ``draftlm.py``, ``dspark.py``) are per-request opt-ins on greedy rows; a window is one upstream
T>1 call per row on the row's own cache, and a rejected tail is cut by ``trim`` or, for caches ``trim`` cannot
cut (a wrapped sliding window, pooled KV, recurrent state), by a ``start_speculative_cache`` transaction
(``rolls_back``). A drafter that declares ``taps`` also gets the hidden states of those target layers at
every committed position (``absorb``). The user option ``YUNSHU_JUMP_FORWARD`` (default off) batches
singleton grammar continuations; T>1 on upstream kernels may round differently from T=1. Ordinary rows
still decode one token a round.

Per-row model state: mRoPE models keep ``_rope_deltas`` / ``_position_ids`` on the language model
between calls (upstream resets it per batch). Rows interleave here, so each call swaps the row's saved
values in and out around the upstream call.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import mlx.core as mx

from .. import engagement
from ..memory_admission import CacheCost
from .decode_set import DecodeSet
from .ngram import LAST_HIDDEN

# attributes an mRoPE language model carries from one call to the next (mrope.clear_rope_state)
STATE_ATTRS = ("_position_ids", "_rope_deltas", "_batch_rope_deltas")


def new_cache(lm: Any) -> list:
    """The row's prompt cache, built as the stock generator builds a single row's."""
    from mlx_vlm.models import cache as vlm_cache

    from ..kernels import window_rows

    window_rows.install()
    return cast(list[Any], window_rows.bind_cache(vlm_cache.make_prompt_cache(lm)))


def _row_per_visual_token(deep: Any, visual: int, length: int) -> bool:
    """True for DeepStack features with one row per VISUAL token: a list of ``[rows, hidden]`` layers or a
    ``[layers, rows, hidden]`` array. Other forms have a row per prompt position (cut as every sequence-aligned input
    is) or carry their own position mask; they go on as they came."""
    if visual == length:
        return False
    if isinstance(deep, list | tuple):
        return all(
            isinstance(x, mx.array) and x.ndim == 2 and x.shape[0] == visual
            for x in deep
        )
    return isinstance(deep, mx.array) and deep.ndim == 3 and deep.shape[1] == visual


class PromptFeatures:
    """A prompt's model inputs: the embeddings of every prompt token (``get_input_embeddings`` of the
    runner, text prompts too) and the model's other prompt kwargs (mRoPE positions, deepstack features,
    per-layer inputs, masks, ...). Sequence-aligned kwargs are cut with the span, as the stock prompt
    batch cuts them (``_slice_sequence_aligned_prompt_kwarg``); everything else is passed whole."""

    def __init__(self, features: dict, length: int):
        from mlx_vlm.generate import ar

        private = set(getattr(ar, "APC_PRIVATE_PROMPT_KEYS", ()))
        kwargs = {
            k: v
            for k, v in features.items()
            if v is not None and k not in private and not k.startswith("_apc")
        }
        embeds = kwargs.pop("inputs_embeds", None)
        if embeds is None:
            raise ValueError(
                "generic round driver row: prompt features lack inputs_embeds"
            )
        if embeds.shape[1] != length:
            raise ValueError(
                f"generic round driver row: {embeds.shape[1]} embedding rows for a {length}-token prompt"
            )
        self.length = length
        self.embeds = embeds  # [1, L, D]
        self._slice = ar._slice_sequence_aligned_prompt_kwarg
        self.aware = [
            k
            for k, v in kwargs.items()
            if isinstance(v, mx.array)
            and ar._prompt_kwarg_batch_size(k, v) == 1
            and ar._is_sequence_aligned_prompt_kwarg(k, v, length)
        ]
        self.kwargs = kwargs

    def span(self, start: int, end: int) -> dict:
        """The upstream call's keyword arguments for prompt positions ``[start, end)``."""
        out = dict(self.kwargs)
        deep = self.kwargs.get("deepstack_visual_embeds")
        mask = self.kwargs.get("visual_pos_masks")
        whole_visual = (
            isinstance(deep, mx.array)
            and deep.ndim == 3
            and deep.shape[1] == self.length
        )
        for k in self.aware:
            if whole_visual and k in ("visual_pos_masks", "deepstack_visual_embeds"):
                continue
            out[k] = self._slice(k, out[k], start=start, stop=end)
        if (
            deep is not None
            and mask is not None
            and mask.shape[-1] == self.length
            and _row_per_visual_token(deep, int(mask.sum().item()), self.length)
        ):
            # upstream moves these rows to the window only while the mask still has the whole prompt's length, which
            # the span's no longer has; without this a later image got the first image's rows
            before = int(mask[:, :start].sum().item())
            count = int(mask[:, start:end].sum().item())
            out["deepstack_visual_embeds"] = (
                [layer[before : before + count] for layer in deep]
                if isinstance(deep, list | tuple)
                else deep[:, before : before + count]
            )
        return out

    @property
    def rope_deltas(self) -> mx.array | None:
        """Explicit decode offsets carried by the prompt (media prompts); None: read from the model."""
        v = self.kwargs.get("rope_deltas")
        return v if isinstance(v, mx.array) else None


class RowState:
    """What of the language model's own state one row owns, saved between calls."""

    def __init__(self) -> None:
        self.saved: dict[str, Any] = {}
        self.rope_deltas: mx.array | None = None  # the decode kwarg (after the prompt)
        # a block drafter's context rows of the prompt's last positions (target tap hiddens), [n, D]
        self.tail: mx.array | None = None


def row_adapter(lm: Any, row: Any):
    """The scope of one model call of ``row``: its LoRA adapter selected (``lora.RowLoRABank.use``), the base
    model for a row without one."""
    adapter = getattr(getattr(row, "req", None), "adapter", None)
    bank = getattr(lm, "row_adapters", None)
    if bank is None:
        if adapter:
            raise ValueError("this model has no LoRA adapter bank")
        return contextlib.nullcontext()
    return bank.use(adapter)


_log = logging.getLogger(__name__)


def _carries_adapter(bank: Any, rows: list) -> bool:
    """Some row of this step selects a LoRA adapter (its forward then differs per row beyond what a stacked layer call can carry)."""
    return bank is not None and any(
        getattr(getattr(r, "req", None), "adapter", None) for r in rows
    )


@contextlib.contextmanager
def row_state(lm: Any, row: Any):
    """The model's own per-row state (``STATE_ATTRS``: mRoPE offsets) swapped in from ``row`` and saved back after."""
    state: RowState = row.state
    for name in STATE_ATTRS:
        if hasattr(lm, name):
            setattr(lm, name, state.saved.get(name))
    try:
        yield
    finally:
        for name in STATE_ATTRS:
            if hasattr(lm, name):
                state.saved[name] = getattr(lm, name)


def _call(lm: Any, row: Any, *args, **kwargs):
    """The upstream call with this row's model state swapped in and saved back after."""
    with row_state(lm, row), row_adapter(lm, row):
        return lm(*args, **kwargs)


@dataclass
class PrefillOnly:
    """One model's prefill-only cache slots (``arch.manifest.PrefillOnlyCaches``) and the memory they may use.

    ``room(prompt_tokens)`` is the bytes the slots may still grow into (None: unbounded); the runner sets it
    from the admission gate."""

    slots: tuple[int, ...]
    room: Callable[[int], int | None] | None = None


def _slot_caches(cache: list, slots: tuple[int, ...]) -> list:
    """The prefill-only sub-caches of a row's cache (the declared slots of every ``CacheList`` layer)."""
    out = []
    for c in cache:
        subs = getattr(c, "caches", None)
        if not subs:
            continue
        for i in sorted({i % len(subs) for i in slots}):
            out.append(subs[i])
    return out


def prefill_only_bytes(cache: list, slots: tuple[int, ...]) -> int:
    return sum(int(c.nbytes) for c in _slot_caches(cache, slots))


def release_prefill_only(cache: list, slots: tuple[int, ...]) -> int:
    """Drop the arrays of the prefill-only slots; returns the bytes released. The sub-caches stay (empty), so
    the layout is unchanged and the model re-expands from its compact cache when it needs them again."""
    freed = 0
    for c in _slot_caches(cache, slots):
        freed += int(c.nbytes)
        c.keys = None
        c.values = None
        c.offset = 0
    return freed


def apc_view(cache: list, slots: tuple[int, ...]) -> list:
    """``cache`` as an APC snapshot sees it: the prefill-only slots empty, nothing else touched (no copy)."""
    from mlx_vlm.models.cache import CacheList

    out = []
    for c in cache:
        subs = getattr(c, "caches", None)
        if not subs:
            out.append(c)
            continue
        keep = {i % len(subs) for i in slots}
        out.append(
            CacheList(*[type(s)() if i in keep else s for i, s in enumerate(subs)])
        )
    return out


def _canonical_ring(c: Any) -> Any:
    """A sliding-window cache in temporal order and at most its window long, as a new object: a ring written
    token by token and one a verify window re-linearized hold the same entries in different physical order."""
    from mlx_vlm.models.cache import RotatingKVCache

    from ..blocks.owned import base_class

    if base_class(type(c)) is not RotatingKVCache or c.keys is None:
        return c
    keep, size = int(c.keep), int(c.max_size)
    parts = []
    for a in (c.keys, c.values):
        a = c._temporal_order(a)
        extra = a.shape[2] - size
        if extra > 0:
            a = mx.concatenate([a[..., :keep, :], a[..., keep + extra :, :]], axis=2)
        parts.append(a)
    out = RotatingKVCache(max_size=size, keep=keep)
    out.keys, out.values = parts
    out.offset, out._idx = c.offset, parts[0].shape[2]
    return out


def canonical_reply_cache(cache: list) -> list:
    """``cache`` as a reply-tail APC entry stores it: sliding-window layers in one canonical ring layout, so
    the entry does not depend on how the reply was decoded (one token at a time or in speculative windows).
    Every other layer is the same object."""
    from mlx_vlm.models.cache import CacheList

    out = []
    for c in cache:
        if type(c) is CacheList:
            canon = [_canonical_ring(s) for s in c.caches]
            if any(a is not b for a, b in zip(canon, c.caches, strict=True)):
                c = CacheList(*canon)
        else:
            c = _canonical_ring(c)
        out.append(c)
    return out


def fit_prefill_only(
    cache: list, spec: PrefillOnly, prompt_tokens: int, span: int
) -> int:
    """Before a prefill span of ``span`` tokens: release the slots when growing them to the end of the prompt
    (and the copy a growth step makes) does not fit ``spec.room``; the model then re-expands from the compact cache. Returns
    the bytes released (0: kept)."""
    if spec.room is None:
        return 0
    held = prefill_only_bytes(cache, spec.slots)
    if held == 0:
        return 0
    have = max(int(getattr(c, "offset", 0)) for c in _slot_caches(cache, spec.slots))
    if have <= 0:
        return 0
    room = spec.room(prompt_tokens)
    # keep the slots only when they can grow to the end of the prompt (a drop in the middle is a late
    # surprise); a growth step concatenates, so one more span of copy is alive with it
    need = held / have * (max(prompt_tokens - have, span) + span)
    if room is not None and need > room:
        return release_prefill_only(cache, spec.slots)
    return 0


def _probe_position_capacity(lm: Any) -> int | None:
    """A learned position table is a hard bound, unlike an extendable rotary base."""
    for holder in (lm, getattr(lm, "model", None), getattr(lm, "transformer", None)):
        for name in ("wpe", "embed_positions", "position_embeddings"):
            table = getattr(holder, name, None)
            shape: tuple[int, ...] = getattr(
                getattr(table, "weight", None), "shape", ()
            )
            if len(shape) == 2:
                return int(shape[0])
    return None


def measure_cache_cost(
    lm: Any,
    slots: tuple[int, ...] = (),
    n1: int = 256,
    n2: int = 512,
    between: Callable[[], None] = lambda: None,
) -> tuple[int, int, int]:
    """Bytes one more prompt token adds to the row's cache, measured on the model's real caches: two short
    prefills (``n1`` and ``n2`` tokens, multiples of the KV step so the capacity is exact) and the
    difference of ``nbytes``. Returns ``(persistent, prefill_only, slot_layers)``: bytes per token that stay
    for decode, bytes per token the prefill-only slots add, and how many layers carry such a slot."""
    capacity = _probe_position_capacity(lm)
    if capacity is not None and max(n1, n2) > capacity:
        raise ValueError("cache cost probe exceeds the learned position table")

    def run(n: int) -> tuple[int, int, int]:
        between()
        cache = new_cache(lm)
        saved = {a: getattr(lm, a) for a in STATE_ATTRS if hasattr(lm, a)}
        try:
            out = lm(mx.zeros((1, n), dtype=mx.int32), cache=cache)
        finally:
            for a, v in saved.items():
                setattr(lm, a, v)
        mx.eval(_logits_of(out), *cache_arrays(cache))
        slot = _slot_caches(cache, slots)
        slot_bytes = sum(int(c.nbytes) for c in slot)
        total = sum(int(getattr(c, "nbytes", 0)) for c in cache)
        del out, cache
        mx.clear_cache()
        return total - slot_bytes, slot_bytes, len(slot)

    p1, s1, _ = run(n1)
    p2, s2, layers = run(n2)
    return CacheCost.from_samples(n1, n2, (p1, s1, 0), (p2, s2, layers))


def _probe_vocab(lm: Any) -> int:
    """Token ids the probe may use: below the model's vocab (an id past the embedding table is an
    out-of-range gather that reads garbage or crashes), 1000 at most; 1 when the size is unknown."""
    for obj in (lm, getattr(lm, "model", None)):
        for path in (("args", "vocab_size"), ("embed_tokens", "weight")):
            node: Any = obj
            for a in path:
                node = getattr(node, a, None)
            if isinstance(node, int):
                return max(1, min(1000, node - 1))
            if node is not None and getattr(node, "shape", None):
                return max(1, min(1000, int(node.shape[0]) - 1))
    return 1


def measure_prefill_workspace(
    lm: Any, step: int = 2048, between: Callable[[], None] = lambda: None
) -> tuple[int, int] | None:
    """Peak bytes one prefill chunk needs beyond the cache it grows, measured on the model's real forward:
    three ``step``-token chunks back to back, the first against a ``step``-token context, the third against
    ``3 * step`` (a longer lever than one chunk apart, so the slope stands out of the noise). Returns ``(fixed, per_context_token)`` bytes of a full chunk, the line through the two
    points. A sparse-attention family whose window is at most ``step`` shows its flat part in ``fixed`` and
    only its dense part (an indexer) in the slope, which a model-type check could not tell. None when the
    probe cannot run."""
    capacity = _probe_position_capacity(lm)
    if capacity is not None and 3 * step > capacity:
        # Out-of-range embedding gathers can segfault instead of raising.
        # Leave the conservative unmeasured estimate in force for this model.
        return None
    cache = new_cache(lm)
    saved = {a: getattr(lm, a) for a in STATE_ATTRS if hasattr(lm, a)}
    work: list[int] = []
    span = _probe_vocab(lm)
    try:
        for i in range(3):
            between()
            ids = (mx.arange(step, dtype=mx.int32) + i * step) % span + 1
            before_cache = sum(int(getattr(c, "nbytes", 0)) for c in cache)
            mx.clear_cache()
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            out = lm(
                ids[None], cache=cache
            )  # whole-chunk logits, as the driver's chunk calls compute them
            mx.eval(_logits_of(out), *cache_arrays(cache))
            peak = mx.get_peak_memory()
            grown = sum(int(getattr(c, "nbytes", 0)) for c in cache) - before_cache
            work.append(max(0, peak - before - grown))
            del out
    finally:
        for a, v in saved.items():
            setattr(lm, a, v)
        del cache
        mx.clear_cache()
    slope = (work[2] - work[0]) // (2 * step)
    return max(0, work[0] - slope * step), max(0, slope)


def _logits_of(out: Any) -> mx.array:
    return cast(mx.array, out.logits if hasattr(out, "logits") else out)


def tap_ids(row: Any) -> list[int] | None:
    """Target layers whose hidden states the row's drafter reads (a block drafter: DSpark / DFlash2)."""
    taps = getattr(getattr(row, "ngram", None), "taps", None)
    return list(taps) if taps else None


def tap_kwargs(row: Any) -> dict:
    """The upstream call arguments that return the row's drafter taps: ``capture_layer_ids`` for layer taps,
    ``return_hidden`` (the final normed hidden) for ``(LAST_HIDDEN,)``."""
    taps = tap_ids(row)
    speech = getattr(row, "speech_tap", None)
    last = bool(getattr(speech, "generated", False))
    if not taps:
        return {"return_hidden": True} if last else {}
    if taps == [LAST_HIDDEN]:
        return {"return_hidden": True}
    return {"capture_layer_ids": taps, **({"return_hidden": True} if last else {})}


def tap_rows(out: Any, row: Any = None) -> mx.array:
    """The captured tap hiddens of an upstream call, concatenated over layers: ``[T, len(taps) * D]``;
    for a drafter that reads the whole hyper-connection stream (``tap_full``) the streams ``kernels.hc_tap`` recorded."""
    drafter = getattr(row, "ngram", None)
    if getattr(drafter, "tap_full", False):
        from ..kernels import hc_tap

        rows = hc_tap.take(list(cast(Any, drafter).taps))
        if rows is None:
            raise RuntimeError(
                "the full hyper-connection taps were not recorded by the upstream call"
            )
        return rows[0]
    states = out.hidden_states
    taps = getattr(drafter, "taps", None)
    if (
        getattr(getattr(row, "speech_tap", None), "generated", False)
        and taps
        and list(taps) != [LAST_HIDDEN]
    ):
        states = states[:-1]  # final normed speech row is separate from layer taps
    return mx.concatenate(states, axis=-1)[0]


def _keep_tail(row: Any, rows: mx.array) -> None:
    """Remember the last ``window`` prompt positions' tap rows (older ones never reach a drafter's ring)."""
    keep = int(getattr(row.ngram, "window", 128))
    tail = rows if row.state.tail is None else mx.concatenate([row.state.tail, rows])
    row.state.tail = tail[-keep:]


def seed_media_rope(lm: Any, row: Any, feats: PromptFeatures) -> None:
    """The mRoPE state of a media prompt restored from the prefix cache, for a model that keeps it on itself.

    A model whose ``get_input_embeddings`` stores ``_position_ids`` / ``_rope_deltas`` on the language model (the
    Qwen3-VL style, an OCR checkpoint among them) and returns no ``rope_deltas`` kwarg would number a restored prompt's suffix from zero and lose the
    image's position shift: the whole prompt's index is rebuilt here from its ids and grids, as the cold prefill's first
    chunk does, so the suffix runs at its true positions (hit == cold)."""
    get_index = getattr(lm, "get_rope_index", None)
    if get_index is None or not hasattr(lm, "_position_ids"):
        return
    given = feats.kwargs.get("position_ids")
    if given is not None and feats.rope_deltas is not None:
        # The family built the whole prompt's index itself. MiniCPM-V 4.7 numbers from its crop grids and refuses to be
        # asked from token ids alone, so its own answer is taken; the state kept is the same as after a rebuild.
        row.state.saved["_position_ids"] = given
        row.state.saved["_rope_deltas"] = feats.rope_deltas
        return
    ids = mx.array(row.req.ids, dtype=mx.int32)[None]
    position_ids, deltas = get_index(
        ids,
        feats.kwargs.get("image_grid_thw"),
        feats.kwargs.get("video_grid_thw"),
        None,
    )
    row.state.saved["_position_ids"] = position_ids
    row.state.saved["_rope_deltas"] = deltas


def prefill(
    lm: Any, row: Any, start: int, end: int, only: PrefillOnly | None = None
) -> mx.array | None:
    """Prompt positions ``[start, end)`` of ``row`` through the model; ``[1, V]`` logits of the last
    prompt position when the span ends the prompt, else None.

    The span ending the prompt runs as the stock generator runs it: everything but the last token as a
    chunk, then the last token alone asking for one row of logits (``logits_to_keep``). The row's decode
    offsets are captured with the stock helper after that call."""
    feats: PromptFeatures = row.features
    if start > 0 and not row.state.saved and hasattr(lm, "_rope_deltas"):
        # A fresh APC row has K/V but no model-local mRoPE state. Upstream
        # treats a missing delta as a new prompt and numbers only the suffix
        # from zero. Text has delta zero; explicit media deltas stay per row.
        delta = feats.rope_deltas
        if delta is not None:
            row.state.saved["_rope_deltas"] = delta
        elif not getattr(row.req, "media", False):
            row.state.saved["_rope_deltas"] = mx.zeros((1, 1), dtype=mx.int32)
        else:
            seed_media_rope(lm, row, feats)
    n = len(row.req.ids)
    if (
        start == 0
        and end < n
        and not row.state.saved
        and getattr(row.req, "media", False)
    ):
        # A media prompt that does not fit one call: the model's own forward would number its first chunk from the
        # chunk's ids with the WHOLE prompt's image grid (mismatch for any mRoPE VLM past the chunk size). The
        # index of the whole prompt is built once here and the model slices it per chunk by the cache offset.
        seed_media_rope(lm, row, feats)
    final = end == n
    stop = end - 1 if final else end
    taps = tap_ids(row)
    extra = tap_kwargs(row)
    speech = getattr(row, "speech_tap", None)
    if speech is not None:
        extra = {**extra, **speech.kwargs()}
    if only is not None and stop > start:
        fit_prefill_only(row.cache, only, n, stop - start)
    if stop > start:
        out = _call(
            lm,
            row,
            mx.array(row.req.ids[start:stop], dtype=mx.int32)[None],
            cache=row.cache,
            inputs_embeds=feats.embeds[:, start:stop],
            n_to_process=stop - start,
            **extra,
            **feats.span(start, stop),
        )
        if taps:
            _keep_tail(row, tap_rows(out, row))
        if speech is not None:
            speech.absorb(out.hidden_states, start)
        if getattr(row.req, "prompt_logprobs", None) is not None:
            from .prompt_logprobs import score_span

            score_span(row, start, _logits_of(out)[0])
        del out  # the chunk's logits are never read; only the cache it advanced matters
    if not final:
        return None
    from mlx_vlm.generate import ar

    out = _call(
        lm,
        row,
        mx.array(row.req.ids[n - 1 : n], dtype=mx.int32)[None],
        cache=row.cache,
        inputs_embeds=feats.embeds[:, n - 1 : n],
        logits_to_keep=1,
        **extra,
        **feats.span(n - 1, n),
    )
    if speech is not None:
        speech.absorb(out.hidden_states, n - 1)
    if taps:
        _keep_tail(row, tap_rows(out, row))
        row.ngram.absorb(row.state.tail)
        row.state.tail = None
    if only is not None:
        release_prefill_only(row.cache, only.slots)  # decode never reads them
    # the decode offsets: the prompt's own, else what the call just recorded on the model
    row.state.rope_deltas = (
        ar.PromptProcessingBatch._capture_rope_deltas_from_prompt_kwargs(
            feats.kwargs, lm, 1
        )
    )
    return _logits_of(out)[:, -1, :]


KV_SIDE_ARRAYS = ("index_keys", "index_position_ids", "index_block_keys")


def cache_arrays(cache: list) -> list:
    """The buffers a row's cache keeps between steps: KV buffers (the raw backing, not the sliced
    ``state`` views, which an evaluation would copy), the per-token side arrays a KV cache keeps
    (``KV_SIDE_ARRAYS``), recurrent / conv state, and the sub-caches of a ``CacheList``."""
    out: list = []
    for c in cache:
        if getattr(c, "keys", None) is not None:
            out += [c.keys, c.values]
            if getattr(c, "k_scales", None) is not None:
                out += [c.k_scales, c.v_scales]
            if getattr(c, "k_biases", None) is not None:
                out += [c.k_biases, c.v_biases]
            # Qwen4 / Flash-Next QSA indexer: raw keys, positions, block keys. Left out, the admission probe measured
            # Qwen4 at 20480 B/token where its checkpoints hold ~23 KB (12-11)
            for name in KV_SIDE_ARRAYS:
                side = getattr(c, name, None)
                if isinstance(side, mx.array):
                    out.append(side)
        elif getattr(c, "caches", None) is not None:
            out += cache_arrays(list(c.caches))
        else:
            out += [a for a in getattr(c, "cache", ()) if isinstance(a, mx.array)]
    return out


def _trimmable(cache: Any, extra: int) -> bool:
    """``cache`` can drop its last ``extra`` positions after they are appended: ``is_trimmable`` now
    and, for a rotating window, still after ``extra`` more positions (it stops trimming once wrapped)."""
    subs = getattr(cache, "caches", None)
    if subs is not None:
        return all(_trimmable(c, extra) for c in subs)
    if not cache.is_trimmable():
        return False
    # a pooled cache's trim cannot un-complete a pooled window (fuzz repro 11-16): its window runs in a transaction
    if callable(getattr(cache, "start_speculation", None)):
        return False
    size = getattr(cache, "max_size", None)
    if size is None:
        return True
    off = getattr(cache, "offset", 0)
    off = int(off.max().item()) if hasattr(off, "max") else int(off)
    # strictly below: ``is_trimmable`` of a rotating cache is ``offset < max_size``, so a window that ends exactly on the
    # size cannot be cut afterwards
    return off + extra < int(size)


def rolls_back(cache: Any, extra: int) -> bool:
    """``cache`` can drop the last ``extra`` window positions after they are appended, by ``trim`` or by a
    speculative cache transaction (mlx-vlm ``start_speculative_cache``): a sliding window that has wrapped
    (the transaction replays the kept positions on the unwrapped snapshot), pooled / compressed KV and
    recurrent state (they record their own state per window position)."""
    subs = getattr(cache, "caches", None)
    if subs is not None:
        return all(rolls_back(c, extra) for c in subs)
    from mlx_vlm.models.cache import BatchRotatingKVCache, RotatingKVCache

    if isinstance(cache, (RotatingKVCache, BatchRotatingKVCache)):
        return True
    if callable(getattr(cache, "start_speculation", None)):
        return True
    return _trimmable(cache, extra)


# "auto" and "q2" / "q3" / "q4" are the lossy YUNSHU_KV_PRECISION options (kernels/quant_kv.py); only this layer carries them
KV_FORMATS = ("bf16", "int8", "auto", "q2", "q3", "q4")


class GenericBatch(DecodeSet):
    """The decoding rows of a generic target. Each row decodes on its own cache, one upstream call per
    row per step: exactly the call a lone request makes, so a row's output does not depend on which
    other rows share the round (solo == concurrent, greedy and seeded).

    A batched forward (left-padded ``BatchKVCache`` rows through ONE upstream call, the stock
    generator's way) runs every projection at M=rows and attention over padding, whose kernels round
    differently from the M=1 decode GEMV; the identity of a row beside others was lost to that
    (measured on Gemma-4: first difference at the per-layer-input projection, then every layer).
    Every row runs in lockstep (``kernels.row_lockstep``), one path for one row or many: each row's own upstream forward as a
    coroutine, its dense and routed-expert projections (all positions of a decode window) read the weight once for every row
    parked at them, each position with the bits of its one-row call. A row's per-forward state (mRoPE offsets, the LoRA
    adapter the bank selects, recorded hyper-connection taps) is swapped in and out with it. Same interface as ``DecodeBatch`` / ``FlashNextBatch`` (``join`` /
    ``leave`` / ``arrays`` / ``forward`` / ``commit``). The window of a row starts with its pending
    token, optionally followed by grammar-forced tokens (no drafter).

    ``row.cache`` is always the row's own cache; ``restore`` has nothing to cut out."""

    def __init__(self, language_model: Any, kv_format: str = "bf16"):
        if kv_format not in KV_FORMATS:
            raise ValueError(f"generic round driver: unknown KV format {kv_format!r}")
        from ..kernels import hc_rows, layer_rows, moe_rows, window_rows, window_ssm

        hc_rows.install(language_model)
        window_rows.install()
        window_rows.mark(language_model)
        window_ssm.mark(language_model)
        moe_rows.install(language_model)
        # the positions of a multimodal-rotary row travel as layer arguments (position_ids / position_embeddings)
        layer_rows.install(language_model)
        self.lm = language_model
        self.kv_format = kv_format
        self.rows: list = []
        self._lens: list[int] = []
        # a hidden-state drafter (Gemma-4 assistant) reads the last layer's output of its own row's window
        self.want_hidden = False
        # per row of the last forward: (1, T, D) normed hidden of the row's window (None: not wanted)
        self.hiddens: list = []
        # per row of the last forward: the tap hiddens of every window position (block drafters), [n, D]
        self.taps: list = []
        self.speech_hiddens: list = []
        # ``time_rows``: evaluate and time the forward of every row with a drafter, so ``row_s[i]`` is that
        # row's own cost in a round that several rows share (None: not timed)
        self.time_rows = False
        self.row_s: list = []

    @property
    def cache(self) -> list | None:
        """Every decoding row's cache (None with no rows)."""
        if not self.rows:
            return None
        return [c for r in self.rows for c in r.cache]

    def _row_arrays(self, row: Any) -> list:
        return cache_arrays(row.cache)

    def join(self, rows: list) -> None:
        """Admit prefilled rows. With int8 KV each row's plain full-attention KV layers are quantized once here
        (``DequantKVCache``); sliding-window and recurrent layers keep their own caches. ``auto`` / ``qN`` quantize
        a row's KV to N bits (``QuantRowCache``; ``auto``: 8-bit once the row's KV reaches 2 GiB), flagging the row
        ``kv_quantized`` so its reply cache is never stored."""
        from ..kernels import window_rows

        for row in rows:
            window_rows.bind_cache(row.cache)
        if self.kv_format in ("auto", "q2", "q3", "q4"):
            from mlx_vlm.models.cache import KVCache

            from ..kernels.quant_kv import QuantRowCache, row_bits

            for row in rows:
                req = getattr(row, "req", None)
                tokens = int(row.n) + int(getattr(req, "max_tokens", 0) or 0)
                bits = row_bits(self.kv_format, row.cache, tokens)
                if bits is not None:
                    row.cache = [
                        QuantRowCache.from_kv(c, bits) if type(c) is KVCache else c
                        for c in row.cache
                    ]
                    row.kv_quantized = True
                    engagement.count("kv_precision")
        elif self.kv_format == "int8":
            from mlx_vlm.models.cache import KVCache

            from ..kernels.int8_kv import DequantKVCache

            for row in rows:
                row.cache = [
                    DequantKVCache.from_kv(c) if type(c) is KVCache else c
                    for c in row.cache
                ]
                engagement.count("kv_precision")
        super().join(rows)

    def forward(self, lens: list[int], tokens: mx.array) -> mx.array:
        """One upstream call per row over its decode window; logits in row/window order."""
        if len(lens) != len(self.rows) or any(int(n) < 1 for n in lens):
            raise ValueError("generic round driver needs a nonempty window per row")
        self._lens = list(lens)
        self.hiddens = [None] * len(lens)
        self.taps = [None] * len(lens)
        self.speech_hiddens = [None] * len(lens)
        self.row_s = [None] * len(lens)
        hidden = self.want_hidden and hasattr(self.lm, "speculative_draft_hidden")
        try:
            return self._forward_rows(lens, tokens, hidden)
        except BaseException:
            self.abort()
            raise

    def _forward_rows(
        self, lens: list[int], tokens: mx.array, hidden: bool
    ) -> mx.array:
        """Every row's upstream call, in lockstep (``kernels.row_lockstep``): each row is its own coroutine over its own
        cache, and the dense / routed-expert projections the rows reach together read their weight once for all of them,
        each position with the bits of its one-row call. One path for one row or many: a lone row is a lockstep of one."""
        starts = [0]
        for n in lens:
            starts.append(starts[-1] + int(n))
        began = time.perf_counter()
        outs = self._forward_lockstep(
            list(range(len(lens))), starts, tokens, hidden, lens
        )
        if (
            self.time_rows
            and len(lens) > 1
            and any(getattr(r, "ngram", None) is not None for r in self.rows)
        ):
            # the rows' forwards were one shared computation: evaluate it once and charge each drafting row its share of
            # the round by window positions (a cost estimate for the window-length policy; no output depends on it)
            mx.eval(*outs, *[a for r in self.rows for a in cache_arrays(r.cache)])
            elapsed = time.perf_counter() - began
            total = sum(int(n) for n in lens)
            for i, (row, n) in enumerate(zip(self.rows, lens, strict=True)):
                if getattr(row, "ngram", None) is not None:
                    self.row_s[i] = elapsed * int(n) / total
        return outs[0] if len(outs) == 1 else mx.concatenate(outs)

    def _row_call(
        self, i: int, row: Any, n: int, at: int, tokens: mx.array, hidden: bool
    ) -> mx.array:
        """The one upstream call of row ``i`` over its ``n``-position window: the body of the serial branch and of a
        lockstep coroutine alike (so a row's arithmetic does not depend on which one ran it). Records the row's hidden /
        tap rows into ``hiddens`` / ``taps``; returns ``[1, V]`` (one position) or ``[n, V]`` logits."""
        from ..kernels.window_rows import window_if

        self.begin_window(row, n)  # the driver opened it already: a no-op here
        kwargs = {}
        if row.state.rope_deltas is not None:
            kwargs["rope_deltas"] = row.state.rope_deltas
        window = tokens[None, at : at + n]
        if hidden and getattr(getattr(row, "ngram", None), "needs_hidden", False):
            with row_adapter(self.lm, row), window_if(n):
                out = self.lm(window, cache=row.cache, return_hidden=True, **kwargs)
            sink = getattr(out, "hidden_states", None)
            if sink:
                self.hiddens[i] = self.lm.speculative_draft_hidden(sink[-1])
        elif taps := tap_kwargs(row):
            with row_adapter(self.lm, row), window_if(n):
                out = self.lm(window, cache=row.cache, **taps, **kwargs)
            if tap_ids(row):
                self.taps[i] = tap_rows(out, row)
        else:
            with row_adapter(self.lm, row), window_if(n):
                out = self.lm(window, cache=row.cache, **kwargs)
        if getattr(getattr(row, "speech_tap", None), "generated", False):
            # MTP's needs_hidden branch and a block drafter's layer-tap branch
            # both return the same final hidden row that speech consumes.
            self.speech_hiddens[i] = out.hidden_states[-1][0]
        logits = _logits_of(out)
        return logits[:, -1, :] if n == 1 else logits[0, :n]

    def _forward_lockstep(
        self,
        picks: list[int],
        starts: list[int],
        tokens: mx.array,
        hidden: bool = False,
        lens: list[int] | None = None,
    ) -> list[mx.array]:
        """The lockstep branch of ``_forward_rows`` for the rows ``picks`` (row ``i``'s window is ``tokens[starts[i] : starts[i] + lens[i]]``; one token when ``lens`` is None):
        each row's own upstream forward as a coroutine, its eligible projections read once for every row parked at them (bits
        equal the one-row call). Returns ``[1, V]`` logits per pick."""
        from ..kernels import row_lockstep

        rows = [self.rows[i] for i in picks]
        if len(picks) > 1 and not getattr(self, "lockstep_logged", False):
            # one line per batch: the served-path proof a verification run matches with --engaged
            self.lockstep_logged = True
            _log.info(
                "generic layer: lockstep rows engaged (%d rows share projections)",
                len(picks),
            )

        def one(i: int, row: Any):
            def run():
                return self._row_call(
                    i,
                    row,
                    1 if lens is None else int(lens[i]),
                    starts[i],
                    tokens,
                    hidden,
                )

            return run

        from ..kernels import hc_tap

        names = [a for a in STATE_ATTRS if hasattr(self.lm, a)]
        # row k -> the hyper-connection streams its forward recorded so far
        taps: dict[int, Any] = {}
        bank = getattr(self.lm, "row_adapters", None)
        # row k -> the LoRA adapter its forward selected (``row_adapter``)
        selected: dict[int, str | None] = {}
        base_adapter = bank.current if bank is not None else None

        def swap(k: int, enter: bool) -> None:
            # each row's own adapter is selected whenever that row runs
            if bank is not None:
                if enter:
                    bank.current = selected.get(k)
                else:
                    selected[k] = bank.current
            saved = rows[k].state.saved
            for name in names:
                if enter:
                    setattr(self.lm, name, saved.get(name))
                else:
                    saved[name] = getattr(self.lm, name)
            if enter:
                hc_tap.restore(taps.pop(k, {}))
            else:
                taps[k] = hc_tap.stash()

        before = {name: getattr(self.lm, name) for name in names}
        try:
            from ..kernels import layer_rows

            with (
                layer_rows.suspended()
                if _carries_adapter(bank, rows)
                else contextlib.nullcontext()
            ):
                return row_lockstep.run_rows(
                    [one(i, r) for i, r in zip(picks, rows, strict=True)],
                    swap if names or bank is not None or hc_tap.installed() else None,
                )
        finally:
            if bank is not None:
                bank.current = base_adapter
            for name, value in before.items():
                setattr(self.lm, name, value)

    def leave(self, gone: list) -> None:
        super().leave(gone)
        # These are temporary forward results, already staged in each live
        # speech tap. Do not retain a finished turn's graph on the batch.
        self.speech_hiddens = []

    def can_trim(self, extra: int = 0, row: Any = None) -> bool:
        """Every cache of ``row`` (default: of the whole decode batch) can cut ``extra`` more window positions
        after appending them: by ``trim`` (plain KV) or by a cache transaction (sliding window, pooled KV,
        recurrent state; ``rolls_back``)."""
        rows = self.rows if row is None else [row]
        return bool(rows) and all(rolls_back(c, extra) for r in rows for c in r.cache)

    # -- the open window of a row (DecodeSet): (window length, cache transaction or None) ---------------

    def _open_window(self, row: Any, n: int) -> tuple:
        """A cache that cannot trim (sliding window, pooled KV, recurrent state) takes a speculative cache
        transaction, a plain KV cache rolls back by ``trim``."""
        from mlx_vlm.speculative.cache_state import start_speculative_cache

        txn = None
        if n > 1 and not all(_trimmable(c, n) for c in row.cache):
            txn = start_speculative_cache(row.cache, n)
        return n, txn

    def _commit_window(self, row: Any, handle: tuple | None, path: Any) -> None:
        """Keep the first ``len(path)`` window positions and cut the rest."""
        used = len(path)
        row.n += used
        n, txn = handle or (used, None)
        if txn is not None:
            from ..kernels import window_rows

            # the kept rows go back in one token at a time, as decode would write them
            with window_rows.replay():
                txn.commit([int(used)])
        elif used < n:
            # a processor can reject a forced token; keep only the verified prefix
            for c in row.cache:
                if not c.is_trimmable():
                    raise RuntimeError(
                        "generic window cache cannot trim a rejected prefix"
                    )
                c.trim(n - used)

    def _abort_window(self, row: Any, handle: tuple) -> None:
        """The row's caches hold ``row.n`` positions again. A cache that advanced and can do neither (recurrent or
        pooled state outside a transaction) marks the row ``broken``: it must not be stepped again.

        Only for a forward the caller knows to have left usable buffers: after a failed evaluation the rows drop their
        caches and start again (``recovery.py``), for K/V a failed Metal command never wrote cannot be told from good."""
        txn = handle[1]
        if txn is not None:
            txn.abort()
            return
        pending = list(row.cache or ())
        while pending:
            c = pending.pop()
            subs = getattr(c, "caches", None)
            if (
                subs is not None
            ):  # a CacheList has no offset of its own: its parts are cut
                pending += list(subs)
                continue
            offset = getattr(c, "offset", None)
            # a pooling cache calls itself trimmable, but its offset counts pooled entries and trim leaves the
            # remainder of the open window: cut by offset it would look intact and be wrong
            if (
                offset is None
                or callable(getattr(c, "start_speculation", None))
                or not c.is_trimmable()
            ):
                row.broken = True
                continue
            extra = int(offset) - int(row.n)
            if extra > 0:
                c.trim(extra)


__all__ = [
    "GenericBatch",
    "PrefillOnly",
    "apc_view",
    "canonical_reply_cache",
    "fit_prefill_only",
    "measure_cache_cost",
    "measure_prefill_workspace",
    "prefill_only_bytes",
    "release_prefill_only",
    "PromptFeatures",
    "RowState",
    "cache_arrays",
    "new_cache",
    "rolls_back",
    "tap_ids",
    "tap_kwargs",
    "tap_rows",
    "prefill",
]
