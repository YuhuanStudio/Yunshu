# Patches upstream mlx-vlm symbols (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Ragged KV helpers and the single-row speculative lane's attention route.

The shared decode batch keeps its keys in slot buffers owned by the round
driver (``round_driver/batch.py``, ``slot_attention`` here). The single-row
speculative lane (``set_dense_lane``) uses the ragged decode kernels without a
ragged cache: its stock ``KVCache`` (decode) / one-row
``BatchKVCache`` (verify) buffer already has the ragged layout (one row, keys at
``0 .. n - 1``), so decode (T = 1) and MTP verify (T <= 8) read it in place on
the token-tile kernel (key-parallel where tensor ops are unavailable), whose
per-token bits do not depend on T — verify equals plain decode. The cache
contents, APC snapshots and the drafter's shared-KV reads are untouched; no
dense K/V view or copy is needed. The drafter's own one-row caches take the
same route (same math, only draft acceptance can move).
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from yunshu_engine.kernels import install_registry

from ..kernels import scope
from ..kernels.patching import PatchSet
from ..kernels.ragged_attention import (
    ragged_decode_attention,
    tile_for,
    tile_ready,
)

STEP = 256


def _round_up(n: int) -> int:
    return -(-max(int(n), 1) // STEP) * STEP


# Per-step host-built index arrays, shared by every attention layer of a step
# (same slots, lengths and buffer shape).
_SHARED: dict = {}


def _shared(key: tuple, build):
    hit = _SHARED.get(key)
    if hit is None:
        if len(_SHARED) > 64:
            _SHARED.clear()
        hit = _SHARED[key] = build()
    return hit


def token_row_index(slots, lengths, H: int, cap: int, T: int) -> mx.array:
    """Flat row ``(slot * H + h) * cap + n + t`` of each new token [B, H, T]. int64 once the
    buffer's row count passes int32 (a 32-bit index would wrap and scatter into other rows)."""
    dtype = (
        mx.int64 if max(slots, default=0) * H * cap + H * cap > 2**31 - 1 else mx.int32
    )
    return mx.array(
        [
            [[(s * H + h) * cap + n + t for t in range(T)] for h in range(H)]
            for s, n in zip(slots, lengths, strict=True)
        ],
        dtype=dtype,
    )


def write_int8_rows(slots: Any, i: int, idx: mx.array, k: mx.array, v: mx.array):
    """Quantize the new keys / values once and scatter codes + scales into layer ``i``'s slot buffers (the one int8 slot write of
    the decode batch and the block attention); returns the layer's new (k, v, k_scales, v_scales) buffers."""
    from ..kernels import ragged_attention as ra

    kq, ks, vq, vs = ra.quantize_kv_pair(k, v)
    k_buf, v_buf, ks_buf, vs_buf = slots.k[i], slots.v[i], slots.ks[i], slots.vs[i]
    assert k_buf is not None and v_buf is not None
    assert ks_buf is not None and vs_buf is not None
    slots.k[i] = _scatter_rows(k_buf, idx, kq)
    slots.v[i] = _scatter_rows(v_buf, idx, vq)
    slots.ks[i] = _scatter_rows(ks_buf, idx, ks)
    slots.vs[i] = _scatter_rows(vs_buf, idx, vs)
    return slots.k[i], slots.v[i], slots.ks[i], slots.vs[i]


def _scatter_rows(buf: mx.array, index: mx.array, x: mx.array) -> mx.array:
    """``buf`` [S, H, CAP, W] with token rows ``index`` (flat ``(slot * H + h)
    * CAP + pos``, shape [B, H, T]) set to ``x`` [B, H, T, W]: one in-place
    scatter for every row of the batch."""
    flat = buf.reshape(-1, buf.shape[-1])
    flat[index] = x
    return flat.reshape(buf.shape)


# ── single-row lane: the kernel over a stock KVCache ─────────────────────────


_CLASSES: dict = {}


def _dense_kv_classes() -> tuple:
    """Plain one-sequence caches (mlx-lm's and mlx-vlm's ``KVCache``)."""
    hit = _CLASSES.get("dense")
    if hit is None:
        from mlx_lm.models.cache import KVCache as LmKVCache

        classes = [LmKVCache]
        try:
            from mlx_vlm.models.cache import KVCache as VlmKVCache

            classes.append(VlmKVCache)
        except ImportError:
            pass
        from ..kernels.int8_kv import Int8KVCache

        classes.append(
            Int8KVCache
        )  # int8 row cache: same single-row layout (codes + scales)
        hit = _CLASSES["dense"] = tuple(classes)
    return hit


def _stock_batch_kv_classes() -> tuple:
    """Both left-padded batch caches: mlx-vlm's BatchGenerator builds its own
    ``mlx_vlm.models.cache.BatchKVCache`` (same fields as mlx-lm's)."""
    hit = _CLASSES.get("batch")
    if hit is None:
        from mlx_lm.models.cache import BatchKVCache as LmBatchKVCache

        classes = [LmBatchKVCache]
        try:
            from mlx_vlm.models.cache import BatchKVCache as VlmBatchKVCache

            classes.append(VlmBatchKVCache)
        except ImportError:
            pass
        hit = _CLASSES["batch"] = tuple(classes)
    return hit


_STATE: dict = {
    "installed": False,
    "format": None,
    "dense_lane": False,
    "patched": set(),
}
_PATCHES = PatchSet()
# (class matcher, patch_fn(cls), verify_patch_fn or None): the families register what they patch
_PATCHERS: list = []


def register_attention_patcher(cls_matcher, patch_fn, verify_patch_fn=None) -> None:
    """A family's gated-attention patcher: ``patch_fn(cls)`` routes ``cls`` through the ragged kernels;
    ``verify_patch_fn()`` (optional, run once) does the same for its speculative verify forward.
    Registered once per matcher (a repeat is ignored)."""
    if any(entry[0] is cls_matcher for entry in _PATCHERS):
        return
    _PATCHERS.append((cls_matcher, patch_fn, verify_patch_fn))


def _attention_modules(language_model: Any) -> list:
    from .decoder import decoder_layers

    return [
        m
        for layer in decoder_layers(language_model)
        if (m := getattr(layer, "self_attn", None)) is not None
    ]


def _attention_classes(language_model: Any) -> list:
    from .owned import base_class

    classes: list = []
    for module in _attention_modules(language_model):
        cls = base_class(
            type(module)
        )  # an owned subclass is patched through the model's own class, once
        if cls not in classes:
            classes.append(cls)
    return classes


def _patcher_for(cls: type):
    return next((entry for entry in _PATCHERS if entry[0](cls)), None)


def supports(language_model: Any) -> bool:
    """True when every attention class of the model is one ``install`` patched (or has a registered patcher to
    patch); a class that merely looks similar (no gate) keeps stock caches."""
    classes = _attention_classes(language_model)
    if not classes:
        return False
    if not all(c in _STATE["patched"] or _patcher_for(c) for c in classes):
        return False
    # The ragged kernels take bf16 queries only and have no stock fallback once a cache is
    # ragged, so an fp16/fp32 checkpoint keeps stock caches.
    wrong = non_bf16_attention(language_model)
    ok = wrong is None
    if not ok:
        from .. import fallbacks

        # counted per call, logged once per process (``supports`` runs for every layer probe)
        fallbacks.record(
            "ragged_kv_off",
            lambda: (
                f"ragged KV off: attention computes in {wrong}, the kernels take bf16"
            ),
        )
    return ok


def non_bf16_attention(language_model: Any) -> Any:
    """The first attention compute dtype that is not bf16 (the packed attention kernels take bf16 only), or None."""
    for module in _attention_modules(language_model):
        dtype = _projection_dtype(module)
        if dtype is not None and dtype != mx.bfloat16:
            return dtype
    return None


def _projection_dtype(attention: Any) -> Any:
    proj = getattr(attention, "q_proj", None)
    if proj is None:
        return None
    # Quantized projections compute in their scales' dtype. A packed weight (uint32: the
    # tuned lane / NAX projections) says nothing about it, so only a float dtype counts.
    for name in ("scales", "weight"):
        dtype = getattr(getattr(proj, name, None), "dtype", None)
        if dtype is not None and mx.issubdtype(dtype, mx.floating):
            return dtype
    return None


def set_dense_lane(active: bool) -> None:
    """Route single-row ``KVCache`` attention (decode and speculative verify)
    through the ragged kernel while the speculative lane steps. Set on the
    single MLX thread, before the step's graphs are built. Inside a family scope the switch is that family's."""
    if not scope.set_flag("dense_lane", bool(active)):
        _STATE["dense_lane"] = bool(active)


def dense_lane_active() -> bool:
    """Whether single-row KVCache attention currently routes through the ragged kernel."""
    return bool(_STATE["dense_lane"])


def _set_dense_lane(value: bool) -> None:
    _STATE["dense_lane"] = bool(value)


scope.bind("dense_lane", dense_lane_active, _set_dense_lane, False)


def _lane_length(cache: Any) -> int | None:
    """Stored keys of a one-row stock cache whose buffer already has the
    ragged layout (keys at ``0 .. n - 1`` of ``cache.keys[0]``): a ``KVCache``,
    or a one-row ``BatchKVCache`` without left padding (the speculative lane's
    verify cache). None for anything else."""
    kind = type(cache)
    # QSA caches own an inner KV cache plus index state; they are not dense
    # lane layouts. Eligibility probes must reject them before reading keys.
    if kind not in _dense_kv_classes() and kind not in _stock_batch_kv_classes():
        return None
    if cache is None or cache.keys is None or cache.keys.shape[0] != 1:
        return None
    if kind in _dense_kv_classes():
        return int(cache.offset)
    if kind in _stock_batch_kv_classes():
        lp = cache.left_padding
        info = getattr(cache, "_yunshu_lane_pad", None)
        if info is None or info[0] is not lp:
            # one host read per left_padding array (it changes on filter /
            # extend, not per step)
            info = (lp, int(lp.reshape(-1)[0].item()) if lp.size == 1 else -1)
            cache._yunshu_lane_pad = info
        return int(cache._idx) if info[1] == 0 else None
    return None


def _window_limit() -> int:
    """Widest speculative window the lane attention takes: the tile kernel
    serves windows of up to ``MAX_WINDOW`` tokens in groups of 8; without it
    (key-parallel fallback) 8."""
    from ..kernels.ragged_attention import MAX_WINDOW

    return MAX_WINDOW if tile_ready() else 8


def _note_lane_miss(queries: Any, keys: Any) -> None:
    """Counted: a lane-cache call (speculative window) the ragged lane does not take; stock attention runs."""
    from .. import fallbacks

    fallbacks.record(
        "dense_lane_attention",
        lambda: (
            f"queries={tuple(queries.shape)} keys={tuple(keys.shape)} dtype={queries.dtype}: stock attention"
        ),
    )


def dense_lane_attention(queries: mx.array, cache: Any, scale: float):
    """The ragged kernel over a one-row stock cache (``_lane_length``) after
    ``update_and_fetch`` stored this step's keys, or None when the call is not
    the lane's (lane off, other cache, shape or dtype)."""
    if not _STATE["dense_lane"]:
        return None
    n = _lane_length(cache)
    if n is None:
        return None
    keys, values = cache.keys, cache.values
    if (
        queries.ndim != 4
        or queries.shape[0] != 1
        or queries.shape[2] > _window_limit()
        or queries.dtype != mx.bfloat16
        or keys.dtype != mx.bfloat16
        or values.dtype != mx.bfloat16
        or queries.shape[-1] != keys.shape[-1]
        or keys.shape[-1] % 32
    ):
        _note_lane_miss(queries, keys)
        return None
    # tile: every token x head of the KV head per pass over the keys (verify
    # reads K/V once); the key-parallel fallback (no tensor ops) keeps the
    # same per-token bits for any T but reads K/V once per token.
    # tile attention kernel is built for head_dim 256 (TREE_VERIFY_SHAPE.attn_head_dim)
    tile = tile_for(keys.shape[-1], queries.shape[1] // keys.shape[1])
    if tile and keys.shape[2] % 64:
        # The tile kernel walks keys in 64-key windows at absolute positions,
        # but pulls the last window back inside a buffer whose capacity is not
        # a multiple of 64 — which moves keys to other columns and changes the
        # bits. Stock caches grow to ``offset + 256`` after a rollback, so the
        # verify cache would have such a capacity while plain decode's does
        # not: pad the buffer (once per growth) so windows never move.
        pad = [(0, 0), (0, 0), (0, _round_up(keys.shape[2]) - keys.shape[2]), (0, 0)]
        cache.keys = keys = mx.pad(keys, pad)
        cache.values = values = mx.pad(values, pad)
    return ragged_decode_attention(
        queries,
        keys,
        values,
        _shared(("offset", (n,)), lambda: mx.array([n], dtype=mx.int32)),
        scale,
        max_length=n,
        row_lengths=(n,),
        impl="tile" if tile else "auto",
    )


# ── install ──────────────────────────────────────────────────────────────────


def _attention(
    self, x, cache, position_ids, position_embeddings, linears=None, verify=False
):
    """qwen3_5 attention over a dense-lane ``KVCache``;
    None hands the call back to the caller's stock path."""
    B, L, _ = x.shape
    limit = _window_limit() if verify else 8
    if not (
        _STATE["dense_lane"]
        and B == 1
        and limit >= L  # prefill keeps the stock path
        and x.dtype == mx.bfloat16
        and _lane_length(cache) is not None
        and cache.keys.dtype == mx.bfloat16
    ):
        return None
    if linears is None:
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
    else:
        q, k, v = linears((self.q_proj, self.k_proj, self.v_proj), x)
    queries, _keys, _values, gate, _ = self._prepare_projected_qkv(
        q, k, v, cache, position_ids, position_embeddings, None
    )
    out = dense_lane_attention(queries, cache, self.scale)
    if out is None:  # a head size the kernel does not take
        out = mx.fast.scaled_dot_product_attention(
            queries,
            _keys,
            _values,
            scale=self.scale,
            mask="causal" if L > 1 else None,
        )
    return out.transpose(0, 2, 1, 3).reshape(B, L, -1), gate


def patch_qwen35_attention(cls) -> None:
    """Route Qwen3.5's gated attention class through the ragged kernel while ``set_dense_lane`` is on."""
    orig = cls.__call__

    def __call__(
        self, x, mask=None, cache=None, position_ids=None, position_embeddings=None
    ):
        res = _attention(self, x, cache, position_ids, position_embeddings)
        if res is None:
            return orig(self, x, mask, cache, position_ids, position_embeddings)
        out, gate = res
        return self.o_proj(out * mx.sigmoid(gate))

    _PATCHES.setattr(cls, "__call__", __call__)


def patch_qwen35_verify() -> None:
    """The same for mlx-vlm's batch-invariant speculative forward."""
    try:
        from mlx_vlm.models.qwen3_5 import speculative_verifier as sv
    except ImportError:  # pragma: no cover - mlx-vlm not installed
        return
    vcls = sv.Qwen3_5BatchInvariantForward
    vorig = vcls._attention

    def _v_attention(
        self, attention, x, mask, cache, position_ids, position_embeddings
    ):
        res = _attention(
            attention,
            x,
            cache,
            position_ids,
            position_embeddings,
            linears=self._linears,
            verify=True,
        )
        if res is None:
            return vorig(
                self, attention, x, mask, cache, position_ids, position_embeddings
            )
        out, gate = res
        return self._linear(attention.o_proj, out * mx.sigmoid(gate))

    _PATCHES.setattr(vcls, "_attention", _v_attention)


def install(language_model: Any) -> bool:
    """Patch each distinct attention class of ``language_model`` through its registered patcher (once), so the
    ragged kernel serves it while ``set_dense_lane`` is on; any other cache keeps the stock path. Returns
    whether every attention class is patched."""
    classes = _attention_classes(language_model)
    verified = _STATE.setdefault("verified", set())
    for cls in classes:
        if cls in _STATE["patched"]:
            continue
        entry = _patcher_for(cls)
        if entry is None:
            continue
        _matcher, patch_fn, verify_fn = entry
        patch_fn(cls)
        _STATE["patched"].add(cls)
        if verify_fn is not None and _matcher not in verified:
            verify_fn()
            verified.add(_matcher)
    _STATE["installed"] = bool(_STATE["patched"])
    return bool(classes) and all(c in _STATE["patched"] for c in classes)


def enable(kv_format: str | None) -> None:
    """No-op for ``None``, kept for the research scripts (``scripts/research/accuracy/common.py``,
    ``scripts/research/round_driver_golden.py``) that call it with None. The ragged batch cache is
    removed, so any format is refused rather than silently ignored."""
    if kv_format is not None:
        raise ValueError(f"enable: ragged KV caches were removed (got {kv_format!r})")


__all__ = [
    "dense_lane_attention",
    "enable",
    "install",
    "set_dense_lane",
]


def slot_attention(
    attn: Any,
    h: mx.array,
    i: int,
    plan: Any,
    slots: Any,
    linear: Any,
    kernel: bool,
) -> mx.array:
    """One attention layer over the decode rows' windows on ragged slot KV; ``h`` [B*T, D]; the keys are written
    to the rows' slots. Every window position is one stock ``sdpa_vector`` call over its own keys (int8 KV: the ragged kernel)."""
    from ..kernels import ragged_attention as ra

    B, T = len(plan.slots), plan.T
    from .attn_plain import head_counts

    H, HKV = head_counts(attn)
    q = linear(attn.q_proj, h)
    k = linear(attn.k_proj, h)
    v = linear(attn.v_proj, h)
    D = int(q.shape[-1]) // H
    q = q.reshape(B, T, H, D).transpose(0, 2, 1, 3)
    k = k.reshape(B, T, HKV, D).transpose(0, 2, 1, 3)
    v = v.reshape(B, T, HKV, D).transpose(0, 2, 1, 3)
    offsets = plan.offsets  # built once per step, shared by every layer
    q = attn.rope(q, offset=offsets)
    k = attn.rope(k, offset=offsets)
    slots._buf(i, k)
    k_buf, v_buf = slots.k[i], slots.v[i]
    assert k_buf is not None and v_buf is not None
    if slots.int8:
        # lossy option (YUNSHU_KV_PRECISION=int8): the window's keys are quantized once on write and every row
        # reads codes + scales through the per-head ragged kernel (bf16 queries; the kernel dequantizes in-kernel)
        k_now, v_now, ks_now, vs_now = write_int8_rows(
            slots, i, plan.scatter_index(HKV, slots.cap), k, v
        )
        out = ra.ragged_decode_attention(
            q.astype(mx.bfloat16),
            k_now,
            v_now,
            plan.lengths,
            attn.scale,
            max_length=plan.max_length,
            k_scales=ks_now,
            v_scales=vs_now,
            row_lengths=plan.length_list,
            slots=plan.slot_ids,
            impl="per_head",
        ).astype(h.dtype)
        out = out.transpose(0, 2, 1, 3).reshape(B * T, H * D)
        int8_result: mx.array = linear(attn.o_proj, out)
        return int8_result
    if B == 1:
        # one row: the same in-place slice copy the stock KV cache makes (a scatter by index costs more per
        # layer: +0.1 ms per step on a 3B model at 8K); the values written are the same
        s, n = int(plan.slots[0]), int(plan.n0[0])
        k_buf[s : s + 1, :, n : n + T, :] = k
        v_buf[s : s + 1, :, n : n + T, :] = v
    else:
        idx = plan.scatter_index(HKV, slots.cap)
        slots.k[i] = k_buf = _scatter_rows(k_buf, idx, k)
        slots.v[i] = v_buf = _scatter_rows(v_buf, idx, v)
    # Every window position is its own stock ``sdpa_vector`` call over exactly the keys it sees: the call a one-token
    # decode makes, so a position's bits are those of a lone decode whatever shares the step and whether it came
    # alone or inside a speculative window. (The ragged kernel reduces keys in another order; it stays the int8 path.
    # A call per position costs about what a plain step costs per layer, and the weights are read once per window.)
    rows_out = []
    for b in range(B):
        s0, n0 = int(plan.slots[b]), int(plan.n0[b])
        parts = []
        for j in range(T):
            n_j = n0 + j + 1
            parts.append(
                mx.fast.scaled_dot_product_attention(
                    q[b : b + 1, :, j : j + 1],
                    k_buf[s0 : s0 + 1, :, :n_j, :],
                    v_buf[s0 : s0 + 1, :, :n_j, :],
                    scale=attn.scale,
                    mask=None,
                )
            )
        rows_out.append(parts[0] if T == 1 else mx.concatenate(parts, axis=2))
    out = rows_out[0] if B == 1 else mx.concatenate(rows_out)
    out = out.transpose(0, 2, 1, 3).reshape(B * T, H * D)
    result: mx.array = linear(attn.o_proj, out)
    return result


def uninstall() -> None:
    """Put back the Qwen3.5 attention classes' own call paths."""
    _PATCHES.restore()
    _STATE["installed"] = False
    _STATE["patched"] = set()
    _STATE["verified"] = set()


install_registry.register("blocks.kv", uninstall, patches=_PATCHES)
