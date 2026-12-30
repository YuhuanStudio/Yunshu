# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/qwen3_5/language.py Qwen3_5GatedDeltaNet.__call__ (see vendor.json)
"""Split-prefill GatedDeltaNet layer, owned in place (MODM post-release row 1, cut 2).

``SplitPrefillGDN`` is the mixin ``blocks.owned.own`` puts in front of a GatedDeltaNet module (both hybrid families share the
class). In a split-invariant prompt segment its ``__call__`` runs the block's explicit body: the no-concatenate fused
convolution + SiLU kernel (``gdn_prefill.fused_conv_silu``) and the fused q/k norm-scale kernel
(``gdn_prefill.fused_norm_scale``) are THE convolution and normalisation of every such call, around upstream's own projections,
gated-delta update and output norm. A call outside the kernels' certified envelope (a decode row, one or two rows, a mask,
a batch, another dtype or kernel size, a cache with history or lengths) and every call outside a split segment is
``super().__call__``: the model's own forward through the class-level patches (decode / verify prework), unchanged. The
split bit is read once at the entry; the fused conv and the norm-scale are no longer installed over the upstream methods.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from . import span

# the signature of the upstream method this body mirrors (a new upstream signature must be reviewed here)
EXPECTED_SIGNATURE = ("self", "inputs", "mask", "cache")

CONV_MIN_ROWS = (
    3  # the fused conv carries the last three input rows as the next conv state
)
CONV_KERNEL = 4
NORM_HEAD_DIM = 128  # the fused norm-scale is the 128-wide GDN head only


def conv_eligible(self: Any, inputs: Any, mask: Any, cache: Any, kwargs: dict) -> bool:
    """The fused conv + norm body takes this call (the certified envelope of the kernels)."""
    B, S, _ = inputs.shape
    return bool(
        not kwargs
        and B == 1
        and S >= CONV_MIN_ROWS
        and inputs.dtype == mx.bfloat16
        and self.conv_kernel_size == CONV_KERNEL
        and self.conv1d.weight.dtype == mx.bfloat16
        and getattr(self.conv1d, "bias", None) is None
        and not self.training
        and mx.default_device() == mx.gpu
        and (cache is None or (not cache.history_capacity and cache.lengths is None))
    )


def normalize_qk(self: Any, q: Any, k: Any):
    """The q/k norm of a split segment: the fused norm-scale kernel on the 128-wide bf16 head WHEN the module's installed norm is
    the lossless default the kernel is certified against (``gdn_qk_eps``); another installed norm (the Flash-Next prework's
    mlx-lm ``normalize_qk``) keeps its own arithmetic, as it did before the layer was owned (cut 2 on Flash-Next changed 3 of 10
    ab identity streams when the fused kernel replaced it)."""
    if (
        getattr(
            getattr(type(self), "_normalize_qk", None), "_yunshu_lossless_qk", False
        )
        and q.ndim == k.ndim == 4
        and q.dtype == k.dtype == mx.bfloat16
        and q.shape[-1] == k.shape[-1] == NORM_HEAD_DIM
        and mx.default_device() == mx.gpu
    ):
        from ..kernels import gdn_prefill

        return gdn_prefill.fused_norm_scale(
            q, inverse=True
        ), gdn_prefill.fused_norm_scale(k, inverse=False)
    if q.ndim == 4 and q.shape[-1] != NORM_HEAD_DIM:
        from .. import fallbacks

        fallbacks.record(
            "gdn_norm_scale_head_dim",
            lambda: f"q={tuple(q.shape)}: stock _normalize_qk",
        )
    return self._normalize_qk(q, k)


class SplitPrefillGDN:
    # the module attributes this mixin reads (declared for the type checker only)
    A_log: Any
    dt_bias: Any
    training: bool
    OWNED_BY = "kernels.gdn_prefill"  # the patching module whose uninstall releases the modules owned with this mixin

    def _causal_conv1d_decode(self, inputs):
        if span.split_active():
            return self.conv1d(inputs)
        return super()._causal_conv1d_decode(inputs)  # type: ignore[misc]

    def __call__(self, inputs, mask=None, cache=None, **kwargs):
        if not span.split_active() or not conv_eligible(
            self, inputs, mask, cache, kwargs
        ):
            return super().__call__(inputs, mask=mask, cache=cache, **kwargs)  # type: ignore[misc]
        from mlx_vlm.models.qwen3_5.language import (
            _qwen3_5_advance_lengths_info,
            gated_delta_update,
        )

        from ..kernels import gdn_prefill

        gated_delta_update = getattr(
            self, "_yunshu_gated_delta_update", gated_delta_update
        )

        B, S, _ = inputs.shape
        mixed_qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs)
        b, a = self._project_gates(inputs)
        z = z.reshape(B, S, -1, self.head_v_dim)
        state = None
        if cache is not None and cache[0] is not None:
            state = cache[0]
            if state.shape[0] != B:
                state = None
        if state is None:
            state = mx.zeros((B, 3, self.conv_dim), dtype=inputs.dtype)
        if mask is not None:
            if mask.shape[0] != B:
                mask = None
            else:
                mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        tail = span.rewind_rows() if cache is not None and mask is None else 0
        if cache is not None:
            if (
                0 < tail < S
            ):  # the interior checkpoint: the conv window after row S - tail
                cut = S - tail
                window = (
                    mixed_qkv[:, cut - 3 : cut]
                    if cut >= 3
                    else mx.concatenate([state[:, cut:], mixed_qkv[:, :cut]], axis=1)
                )
                span.record_rewind(cache, 0, mx.contiguous(window))
            cache.update_window(0, mixed_qkv[:, S - 3 :], 3)
        conv_out = gdn_prefill.fused_conv_silu(state, mixed_qkv, self.conv1d.weight)
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                strict=True,
            )
        ]
        q, k = normalize_qk(self, q, k)

        def recur(lo: int, hi: int):
            return gated_delta_update(
                q[:, lo:hi],
                k[:, lo:hi],
                v[:, lo:hi],
                a[:, lo:hi],
                b[:, lo:hi],
                self.A_log,
                self.dt_bias,
                mask=mask,
                use_kernel=not self.training,
                cache=cache,
            )[0]

        if 0 < tail < S:
            # two calls of the sequential step kernel carry the fp32 state between them: the same arithmetic as one call,
            # with the state after row S - tail readable in between
            first = recur(0, S - tail)
            span.record_rewind(cache, 1, cache.cache[1])
            out = mx.concatenate([first, recur(S - tail, S)], axis=1)
        else:
            out = recur(0, S)
        if cache is not None and hasattr(cache, "advance"):
            cache.advance(S)
            _qwen3_5_advance_lengths_info(cache, S)
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


def own_all(lm: Any, gdn_cls: type) -> int:
    """Own every GatedDeltaNet module of ``lm`` whose model class is ``gdn_cls`` (or a subclass); the number owned."""
    from . import owned

    count = 0
    for _, module in lm.named_modules():
        if issubclass(owned.base_class(type(module)), gdn_cls):
            owned.own(module, SplitPrefillGDN)
            count += 1
    return count
