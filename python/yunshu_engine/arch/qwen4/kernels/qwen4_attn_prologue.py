# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/qwen3_5/language.py Qwen3_5Attention._prepare_projected_qkv and mlx_vlm/models/rope_utils.py (see vendor.json)
"""Flash-Next attention prologue: q / k RMSNorm and MRoPE in one launch after MLX's own mean-of-squares.

Upstream's ``_prepare_projected_qkv`` runs, for the queries and again for the keys: an fp32 cast, a square, a
reduce, a compiled normalize tail (``y * rsqrt(mean + eps) * (1 + w)``), then a transposed copy and an MRoPE kernel
per operand: 13 dispatches per full-attention layer on a 2-row window. Here the cast + square + mean stay MLX ops (so the
reduction order is MLX's, bit for bit), and ONE kernel does the tail arithmetic, the bf16 rounding and the MRoPE
rotation (the lines of ``rope_utils._mrope_apply_kernel``), reading the projections where they lie and writing the
``[B, H, L, D]`` queries and keys. The gate is not copied: it is the second half of each head's q projection.

``prepare_projected_qkv`` is upstream's method with that one step replaced; every other line (positions, mask
slicing, cache update) is upstream's. ``install`` swaps it onto the Qwen4 attention class and raises if the
upstream class or signature is not the one patched (vendor.json pins the upstream source hash).

The batched decode rows take ``qk_norm_rope_rows`` instead (flashnext.qsa_rows hoists it out of the per-row
calls): one ``mx.fast.rms_norm`` per operand over the stacked rows -- row-invariant, unlike the mean this
path replaces -- and one launch of _SOURCE's rope slot loop over the normed rows.
"""

from __future__ import annotations

import inspect
import logging
from functools import cache
from typing import Any

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.mrope import rows_positions

logger = logging.getLogger(__name__)
EXPECTED_SIGNATURE = (
    "self",
    "q_proj_output",
    "keys",
    "values",
    "cache",
    "position_ids",
    "position_embeddings",
    "mask",
)
HALF_SPLIT, EVEN_ODD = "half_split", "even_odd"

_SOURCE = """
    const uint lid = thread_position_in_threadgroup.x;
    const uint lsize = threads_per_threadgroup.x;
    const int g = int(threadgroup_position_in_grid.x);
    const int Bn = qp_shape[0];
    const int Ln = qp_shape[1];
    const int qrows = Bn * Ln * H;
    const bool is_q = g < qrows;
    const int idx = is_q ? g : g - qrows;
    const int heads = is_q ? H : HKV;
    const int h = idx % heads;
    const int bl = idx / heads;
    const int l = bl % Ln;
    const int b = bl / Ln;
    const device T* xp = is_q ? (qp + long(bl * H + h) * (2 * D)) : (kp + long(bl * HKV + h) * D);
    const device T* wp = is_q ? qw : kw;
    const float mean = is_q ? qm[bl * H + h] : km[bl * HKV + h];
    const float inv = RSQRT(mean + eps[0]);

    threadgroup T normed[D];
    for (int e = int(lid); e < D; e += int(lsize)) {
        float y = float(xp[e]);
        float a = y * inv;
        float w = 1.0f + float(wp[e]);
        normed[e] = static_cast<T>(a * w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int half_dim = ROT / 2;
    const int slots = half_dim + D - ROT;
    device T* op = is_q ? (q_out + long((b * H + h) * Ln + l) * D)
                        : (k_out + long((b * HKV + h) * Ln + l) * D);
    for (int slot = int(lid); slot < slots; slot += int(lsize)) {
        if (slot >= half_dim) {
            int pass_d = ROT + slot - half_dim;
            op[pass_d] = normed[pass_d];
            continue;
        }
        int freq_idx = slot;
        int axis = int(position_selector[freq_idx]);
        float pos = static_cast<float>(POS3 == 1 ? position_ids[(axis * Bn + b) * Ln + l] : position_ids[b * Ln + l]);
        float angle = pos * static_cast<float>(inv_freq[freq_idx]);
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        int d = PAIRING == 1 ? freq_idx * 2 : freq_idx;
        int pair_d = PAIRING == 1 ? d + 1 : d + half_dim;
        float a = static_cast<float>(normed[d]);
        float p = static_cast<float>(normed[pair_d]);
        op[d] = static_cast<T>(a * c - p * s);
        op[pair_d] = static_cast<T>(p * c + a * s);
    }
"""

# The rope-only sibling of _SOURCE for the batched decode rows (qk_norm_rope_rows): the norm already
# happened (mx.fast.rms_norm, bit-equal to the mean + in-kernel tail -- gap26), so the kernel copies
# the normed rows from global memory and runs _SOURCE's slot loop verbatim. The q input is contiguous
# [B, L, H, D] (the gate half was split off by the projection layout), so its row stride is D, not
# the projection's 2 * D; everything from the threadgroup barrier on is the base kernel's own text.
_ROPE_SOURCE = """
    const uint lid = thread_position_in_threadgroup.x;
    const uint lsize = threads_per_threadgroup.x;
    const int g = int(threadgroup_position_in_grid.x);
    const int Bn = qn_shape[0];
    const int Ln = qn_shape[1];
    const int qrows = Bn * Ln * H;
    const bool is_q = g < qrows;
    const int idx = is_q ? g : g - qrows;
    const int heads = is_q ? H : HKV;
    const int h = idx % heads;
    const int bl = idx / heads;
    const int l = bl % Ln;
    const int b = bl / Ln;
    const device T* xp = is_q ? (qn + long(bl * H + h) * D) : (kn + long(bl * HKV + h) * D);

    threadgroup T normed[D];
    for (int e = int(lid); e < D; e += int(lsize)) {
        normed[e] = xp[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int half_dim = ROT / 2;
    const int slots = half_dim + D - ROT;
    device T* op = is_q ? (q_out + long((b * H + h) * Ln + l) * D)
                        : (k_out + long((b * HKV + h) * Ln + l) * D);
    for (int slot = int(lid); slot < slots; slot += int(lsize)) {
        if (slot >= half_dim) {
            int pass_d = ROT + slot - half_dim;
            op[pass_d] = normed[pass_d];
            continue;
        }
        int freq_idx = slot;
        int axis = int(position_selector[freq_idx]);
        float pos = static_cast<float>(POS3 == 1 ? position_ids[(axis * Bn + b) * Ln + l] : position_ids[b * Ln + l]);
        float angle = pos * static_cast<float>(inv_freq[freq_idx]);
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        int d = PAIRING == 1 ? freq_idx * 2 : freq_idx;
        int pair_d = PAIRING == 1 ? d + 1 : d + half_dim;
        float a = static_cast<float>(normed[d]);
        float p = static_cast<float>(normed[pair_d]);
        op[d] = static_cast<T>(a * c - p * s);
        op[pair_d] = static_cast<T>(p * c + a * s);
    }
"""

# the rsqrt of the compiled normalize tail: "precise" equals upstream's bit for bit (fnfuse-utest4: 0 of 20 arrays differ),
# "fast" and "recip_sqrt" do not (1 and 2 of 20); the variants stay for the probe in the test log
RSQRT_VARIANTS = {
    "precise": "metal::precise::rsqrt",
    "fast": "metal::rsqrt",
    "recip_sqrt": "1.0f / metal::sqrt",
}
RSQRT = "precise"


@cache
def _kernel(rsqrt: str):
    return mx.fast.metal_kernel(
        name=f"yunshu_q4_attn_prologue_{rsqrt}",
        input_names=[
            "qp",
            "kp",
            "qm",
            "km",
            "qw",
            "kw",
            "eps",
            "position_ids",
            "inv_freq",
            "position_selector",
        ],
        output_names=["q_out", "k_out"],
        source=_SOURCE.replace("RSQRT", RSQRT_VARIANTS[rsqrt]),
    )


@cache
def _rope_kernel():
    return mx.fast.metal_kernel(
        name="yunshu_q4_attn_rope_rows",
        input_names=[
            "qn",
            "kn",
            "position_ids",
            "inv_freq",
            "position_selector",
        ],
        output_names=["q_out", "k_out"],
        source=_ROPE_SOURCE,
    )


@mx.compile
def _mean_square(x: mx.array) -> mx.array:
    return mx.mean(mx.square(x.astype(mx.float32)), axis=-1, keepdims=True)


@cache
def _eps(value: float) -> mx.array:
    return mx.array([value], dtype=mx.float32)


def qk_norm_rope(
    at: Any,
    q_proj_output: mx.array,
    keys: mx.array,
    position_ids: mx.array,
    rsqrt: str | None = None,
) -> tuple[mx.array, mx.array]:
    """``(queries [B, H, L, D], keys [B, Hkv, L, D])``: both normed (Qwen4 centered weights) and rotated."""
    rope = at.rotary_emb
    b, length, _ = q_proj_output.shape
    position_ids = rows_positions(position_ids, b)
    heads, kv = int(at.num_attention_heads), int(at.num_key_value_heads)
    dim = int(keys.shape[-1]) // kv
    q_view = q_proj_output.reshape(b, length, heads, 2 * dim)[..., :dim]
    q_mean = _mean_square(q_view)
    k_mean = _mean_square(keys.reshape(b, length, kv, dim))
    tg = 32 * min(8, -(-dim // 32))
    pairing = 1 if getattr(rope, "pairing", HALF_SPLIT) == EVEN_ODD else 0
    q_out, k_out = _kernel(rsqrt or RSQRT)(
        inputs=[
            q_proj_output,
            keys,
            q_mean,
            k_mean,
            at.q_norm.weight,
            at.k_norm.weight,
            _eps(float(at.q_norm.eps)),
            position_ids,
            rope.inv_freq,
            rope.position_selector,
        ],
        template=[
            ("T", mx.bfloat16),
            ("D", dim),
            ("H", heads),
            ("HKV", kv),
            ("ROT", int(rope.dim)),
            ("PAIRING", pairing),
            ("POS3", 1 if position_ids.ndim == 3 else 0),
        ],
        grid=(tg * b * length * (heads + kv), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, heads, length, dim), (b, kv, length, dim)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return q_out, k_out


def qk_norm_rope_rows(
    at: Any,
    q_stack: mx.array,
    k_stack: mx.array,
    position_ids: mx.array,
) -> tuple[mx.array, mx.array]:
    """``qk_norm_rope`` over several rows at once: the same ``(queries [B, H, L, D], keys [B, Hkv, L, D])``
    as B per-row calls, with the mean-of-squares tail replaced by one ``mx.fast.rms_norm`` per operand.

    The batched decode rows of a step share this call: ``mx.fast.rms_norm`` is row-invariant (one call on
    the stack gives every row its per-row bits -- gap26) where MLX's own mean changes reduction plan with
    the row count, and it runs the norm as one kernel over the fp32 ``1 + weight`` scale cached per weight
    identity (the fused_rms_norm port's cache, the same bits item-3 gated). The rope is _SOURCE's slot
    loop over the normed rows in one launch. The per-row mean kernels (square + row_reduce + scale) and
    the per-row prologue launches this replaces are the c8 decode's tail tax."""
    from yunshu_engine.arch.qwen4.kernels.fused_rms_norm import _scale

    rope = at.rotary_emb
    b, length, _ = q_stack.shape
    position_ids = rows_positions(position_ids, b)
    heads, kv = int(at.num_attention_heads), int(at.num_key_value_heads)
    dim = int(k_stack.shape[-1]) // kv
    q_view = q_stack.reshape(b, length, heads, 2 * dim)[..., :dim]
    k_view = k_stack.reshape(b, length, kv, dim)
    qn = mx.fast.rms_norm(q_view, _scale(at.q_norm), at.q_norm.eps).astype(mx.bfloat16)
    kn = mx.fast.rms_norm(k_view, _scale(at.k_norm), at.k_norm.eps).astype(mx.bfloat16)
    tg = 32 * min(8, -(-dim // 32))
    pairing = 1 if getattr(rope, "pairing", HALF_SPLIT) == EVEN_ODD else 0
    q_out, k_out = _rope_kernel()(
        inputs=[
            qn,
            kn,
            position_ids,
            rope.inv_freq,
            rope.position_selector,
        ],
        template=[
            ("T", mx.bfloat16),
            ("D", dim),
            ("H", heads),
            ("HKV", kv),
            ("ROT", int(rope.dim)),
            ("PAIRING", pairing),
            ("POS3", 1 if position_ids.ndim == 3 else 0),
        ],
        grid=(tg * b * length * (heads + kv), 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, heads, length, dim), (b, kv, length, dim)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    _C_QSA_PROLOGUE_ROWS_CALLS[0] += 1
    if _C_QSA_PROLOGUE_ROWS_CALLS[0] == 1:
        logger.info(
            "Qwen4 QSA rows: batched q / k tail (one rms_norm per operand + one rope kernel "
            "over the stacked rows)"
        )
    return q_out, k_out


def usable(
    at: Any, q_proj_output: Any, keys: Any, position_ids: Any, position_embeddings: Any
) -> bool:
    """The attention has the shape this kernel takes: default-type MRoPE (``fused_apply``), 2-D or 3-D position ids, bf16."""
    rope = getattr(at, "rotary_emb", None)
    if (
        rope is None
        or not getattr(rope, "fused_apply", False)
        or position_embeddings is not None
    ):
        return False
    if not isinstance(position_ids, mx.array) or position_ids.ndim not in (2, 3):
        return False
    heads, kv = int(at.num_attention_heads), int(at.num_key_value_heads)
    if q_proj_output.ndim != 3 or keys.ndim != 3 or kv == 0:
        return False
    dim = int(keys.shape[-1]) // kv
    return bool(
        q_proj_output.dtype == mx.bfloat16
        and keys.dtype == mx.bfloat16
        and int(q_proj_output.shape[-1]) == heads * dim * 2
        and at.q_norm.weight.shape == (dim,)
        and at.k_norm.weight.shape == (dim,)
        and dim in (64, 128, 256)
        and int(rope.dim) % 2 == 0
        and int(rope.dim) <= dim
    )


_CACHE_POSITIONS = mx.zeros(
    (3, 1, 1), dtype=mx.int32
)  # stands for the 3-D ids built from the cache offset
_BASE: list[Any] = [
    None
]  # upstream's method, kept for calls this kernel does not take (counted)


def prepare_projected_qkv(
    self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask
):
    """Upstream's ``Qwen3_5Attention._prepare_projected_qkv`` with the norm + rope step fused (see the module doc)."""
    B, L, _ = q_proj_output.shape
    explicit_positions = position_ids is not None
    # positions built from the cache offset are 3-D ids, which the kernel takes
    if not usable(
        self,
        q_proj_output,
        keys,
        position_ids if explicit_positions else _CACHE_POSITIONS,
        position_embeddings,
    ):
        from yunshu_engine import fallbacks

        fallbacks.record(
            "qwen4_attn_prologue",
            lambda: (
                f"q {q_proj_output.dtype} {tuple(q_proj_output.shape)} keys {tuple(keys.shape)} "
                f"position_embeddings={position_embeddings is not None} "
                f"position_ids {getattr(position_ids, 'shape', None)}: upstream prologue"
            ),
        )
        return getattr(type(self), "_yunshu_prologue_base", _BASE[0])(
            self,
            q_proj_output,
            keys,
            values,
            cache,
            position_ids,
            position_embeddings,
            mask,
        )
    kv_seq_len = L
    if not explicit_positions:
        cache_offset = cache.offset
        if isinstance(cache_offset, mx.array) and cache_offset.ndim > 0:
            offsets = mx.maximum(cache_offset[:B], 0)
            kv_seq_len = kv_seq_len + offsets + 1
            position_ids = offsets[:, None] + mx.arange(L)[None, :]
            position_ids = mx.expand_dims(position_ids, axis=0)
            position_ids = mx.tile(position_ids, (3, 1, 1))
        else:
            if isinstance(cache_offset, mx.array):
                cache_offset = int(cache_offset.item())
            kv_seq_len += cache_offset + 1
            position_ids = mx.arange(cache_offset, cache_offset + L)
            position_ids = mx.expand_dims(position_ids, axis=0)
            position_ids = mx.tile(position_ids, (3, 1, 1))
    else:
        kv_seq_len += cache.offset + 1 if cache is not None else 0

    _C_QSA_PROLOGUE_CALLS[0] += 1
    if _C_QSA_PROLOGUE_CALLS[0] == 1:
        logger.info(
            "Qwen4 attention prologue fused (q / k norm + MRoPE, one kernel after the mean)"
        )
    queries, keys = qk_norm_rope(self, q_proj_output, keys, position_ids)
    _, gate = mx.split(
        q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
    )
    gate = gate.reshape(B, L, -1)
    values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)

    if mask is not None and isinstance(mask, mx.array):
        if (
            cache is not None
            and hasattr(cache, "_idx")
            and hasattr(cache, "left_padding")
        ):
            kv_seq_len = int(cache._idx) + L
        elif isinstance(kv_seq_len, mx.array):
            kv_seq_len = kv_seq_len.max().item()
        mask = mask[..., : int(kv_seq_len)]

    if cache is not None:
        # a long context's decode-sized update goes to the cache's tail segment (qsa_index_capacity): no full-buffer copy
        segments = getattr(cache, "update_segments", None)
        got = segments(keys, values) if segments is not None else None
        keys, values = got if got is not None else cache.update_and_fetch(keys, values)
    return queries, keys, values, gate, mask


def _language() -> Any:
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    language = qwen4_first_module("language")
    if language is None:
        raise RuntimeError("the installed mlx-vlm has no Qwen4 language module")
    return language


from yunshu_engine.kernels import install_registry
from yunshu_engine.kernels.patching import PatchSet

_C_QSA_PROLOGUE_CALLS = engagement.cheap("qsa.prologue.calls")
_C_QSA_PROLOGUE_ROWS_CALLS = engagement.cheap("qsa.prologue.rows_calls")

_PATCHES = PatchSet()


def install(model: Any) -> None:
    """Swap the method onto the Qwen4 attention class (idempotent); raises if upstream's is not the one patched."""
    cls = _language().Qwen4ExpAttention
    current = cls._prepare_projected_qkv
    if getattr(current, "_yunshu_prologue", False):
        return
    names = tuple(inspect.signature(current).parameters)
    if names != EXPECTED_SIGNATURE:
        raise RuntimeError(
            f"Qwen3_5Attention._prepare_projected_qkv is {names}, patched as {EXPECTED_SIGNATURE}: "
            "review arch/qwen4/kernels/qwen4_attn_prologue.py against the new upstream source (just vendor-check)"
        )
    _BASE[0] = current
    prepare_projected_qkv._yunshu_prologue = True  # type: ignore[attr-defined]
    for _, module in model.named_modules():
        if isinstance(module, cls) and not getattr(
            type(module)._prepare_projected_qkv, "_yunshu_prologue", False
        ):
            _PATCHES.bind(module, "_yunshu_prologue_base", current)
            _PATCHES.bind(module, "_prepare_projected_qkv", prepare_projected_qkv)


def uninstall() -> None:
    """Put back the attention class's own ``_prepare_projected_qkv``."""
    _PATCHES.restore()


install_registry.register(
    "arch.qwen4.kernels.qwen4_attn_prologue", uninstall, patches=_PATCHES
)
