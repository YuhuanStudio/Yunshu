# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/inkling2/language.py `Attention.__call__` @ v0.8.1
"""Inkling 2 attention with the banded mask and the sink column built in one kernel.

``SinkMaskAttention`` is an owned-module mixin: the model's own ``Attention`` instance keeps its identity, parameters and class name; its
``__call__`` is the upstream body with one change, the mask + sink concatenation replaced by ``arch.inkling2.attn_relbias.banded_sink_mask`` (the
mask exists once, with the sink as its last column). A call the kernel does not cover (left-padded batch caches, rotating caches, a
sharded module, no Metal) runs the upstream ``__call__`` untouched.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.arch.inkling2.attn_relbias import banded_sink_mask
from yunshu_engine.blocks import owned

from ...blocks.owned import unbound_class


class _Fused:
    """The row-concatenated projection weight of one attention module and the column bounds of each projection in its output."""

    def __init__(self, weight, bounds):
        self.weight = weight
        self.bounds = bounds
        self.side = None  # decode-only quantized copy of ``weight`` (``_Side``), a lossy user option


class _Side:
    """Decode-only affine-quantized copies of one attention module's projections (the dense weights stay for prefill and verify)."""

    GROUP = 64

    def __init__(self, bits):
        self.bits = bits
        self.items = {}

    def add(self, name, weight):
        self.items[name] = mx.quantize(weight, group_size=self.GROUP, bits=self.bits)
        mx.eval(*self.items[name])

    def matmul(self, name, x):
        wq, scales, biases = self.items[name]
        return mx.quantized_matmul(
            x, wq, scales, biases, transpose=True, group_size=self.GROUP, bits=self.bits
        )


def _prepare_projected(self, x, q, k, v, r):
    """Upstream ``Attention._prepare_heads`` after its q / r projections (the same code, the projected rows given)."""
    batch, length, _ = x.shape
    cfg = self.config
    q = q.reshape(batch, length, self.n_heads, self.head_dim)
    k = k.reshape(batch, length, self.n_kv, self.head_dim)
    v = v.reshape(batch, length, self.n_kv, self.head_dim)
    r = r.reshape(batch, length, self.n_heads, cfg.d_rel)
    if (
        cfg.loop_config is not None
        and not self.training
        and cfg.use_value_norm_no_gamma
        and x.dtype == mx.bfloat16
    ):
        from mlx_vlm.models.inkling2.kernels import prepare_attention_heads

        prepared = prepare_attention_heads(
            q,
            k,
            v,
            r,
            self.q_scale,
            self.rel_scale,
            cfg.qk_l2_clip_threshold,
            cfg.rel_l2_clip_threshold,
            cfg.rms_norm_eps,
        )
        if prepared is not None:
            return prepared
    from mlx_vlm.models.inkling2.language import l2_clip

    q = l2_clip(q, cfg.qk_l2_clip_threshold, self.q_scale)
    k = l2_clip(k, cfg.qk_l2_clip_threshold)
    if cfg.use_value_norm_no_gamma:
        v = mx.fast.rms_norm(v.astype(mx.float32), None, cfg.rms_norm_eps).astype(
            x.dtype
        )
    r = l2_clip(r, cfg.rel_l2_clip_threshold, self.rel_scale)
    return q, k, v, r


class SinkMaskAttention:
    OWNED_BY = "arch.inkling2.attention"

    def _dq(self, name, x, length):
        """A projection at decode: the quantized side copy when the option built one, else the dense projection."""
        fused = getattr(self, "_yunshu_fused", None)
        side = fused.side if fused is not None else None
        if side is not None and length == 1 and name in side.items:
            return side.matmul(name, x)
        return self._project(getattr(self, name), x)

    def __call__(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
        from mlx_vlm.models.cache import AttentionSinkKVCache

        kv = cache[0] if cache is not None else None
        if (
            not isinstance(kv, AttentionSinkKVCache)
            or getattr(kv, "left_padding", None) is not None
            or self.sharding_group is not None
            or not mx.metal.is_available()
            or mx.default_device() != mx.gpu
        ):
            engagement.count("inkling2_sink_mask_upstream")
            return super().__call__(x, key_input, value_input, cache, conv_mask)
        engagement.count("inkling2_sink_mask")
        b, length, _ = x.shape
        cfg = self.config
        conv = cache[1]
        key_input = x if key_input is None else key_input
        value_input = x if value_input is None else value_input
        fused = getattr(self, "_yunshu_fused", None)
        if fused is not None and length == 1 and x.dtype == fused.weight.dtype:
            engagement.count("inkling2_fused_projections")
            side = fused.side
            rows = side.matmul("fused", x) if side else x @ fused.weight.T
            parts = {n: rows[..., a:z] for n, (a, z) in fused.bounds.items()}
            gate = parts["gate_proj"]
            sinks = parts["sink_proj"]
            same = key_input is x and value_input is x and "k_proj" in parts
            k = parts["k_proj"] if same else self._dq("k_proj", key_input, length)
            v = parts["v_proj"] if same else self._dq("v_proj", value_input, length)
        else:
            fused = None
            k = self._project(self.k_proj, key_input)
            v = self._project(self.v_proj, value_input)
        if self.is_sliding:
            k = self.k_sconv(k, conv, conv_mask)
            v = self.v_sconv(v, conv, conv_mask)
        else:
            k = self.k_sconv(k, key_input, conv, conv_mask)
            v = self.v_sconv(v, value_input, conv, conv_mask)
        if fused is not None:
            q, k, v, r = _prepare_projected(
                self, x, parts["q_proj"], k, v, parts["r_proj"]
            )
        else:
            q, k, v, r = self._prepare_heads(x, k, v)
        if not self.is_sliding and cfg.log_scaling_n_floor is not None:
            offset = kv.offset
            positions = mx.arange(length) + mx.array(offset)[..., None] + 1
            tau = 1 + cfg.log_scaling_alpha * mx.log(
                mx.maximum(positions / cfg.log_scaling_n_floor, 1)
            )
            q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
            r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
        q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
        k, v = kv.update_and_fetch(k, v)
        size = k.shape[2]
        sinks = (self.sink_proj(x) if fused is None else sinks).transpose(0, 2, 1)
        mask = banded_sink_mask(
            r,
            self.rel_proj.astype(x.dtype),
            mx.contiguous(sinks),
            k,
            self.sliding,
            self.rel_extent,
        )
        k, v = kv.with_sink(size)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
        out = (
            out.astype(mx.float32)
            * mx.sigmoid(
                (self._project(self.gate_proj, x) if fused is None else gate).astype(
                    mx.float32
                )
            )
        ).astype(x.dtype)
        return self._gather_features(
            self._dq("o_proj", self._gather_features(out), length)
        )


def fuse_projections(module: Any, with_kv: bool) -> bool:
    """Concatenate the projections that read the layer input (q, r, gate, sink; plus k, v where the key / value input is x: a sliding layer outside the looped core)
    into one weight, and leave each projection's ``weight`` a slice of it (a row slice of a contiguous array shares its buffer: no second copy)."""
    names = ["q_proj", "r_proj", "gate_proj", "sink_proj"]
    if with_kv:
        names += ["k_proj", "v_proj"]
    projections = [getattr(module, n) for n in names]
    if module.sharding_group is not None or any(
        unbound_class(type(p)).__name__ != "Linear"
        or "bias" in p
        or p.weight.dtype != mx.bfloat16
        for p in projections
    ):
        return False
    weight = mx.concatenate([p.weight for p in projections], axis=0)
    bounds, at = {}, 0
    for n, p in zip(names, projections, strict=True):
        bounds[n] = (at, at + p.weight.shape[0])
        at += p.weight.shape[0]
    views = [weight[a:z] for a, z in bounds.values()]
    mx.eval(weight, *views)
    for p, view in zip(projections, views, strict=True):
        p.weight = view
    module._yunshu_fused = _Fused(weight, bounds)
    return True


def set_decode_quant(model: Any, bits: int | None) -> int:
    """Build (``bits`` 8 or 6) or drop (None / 0) the decode-only quantized projection copies of every fused attention module; the number built.

    LOSSY: the single-token decode reads affine group-64 ``bits``-bit weights, prefill and verify blocks read the dense weights. The side copies cost
    ``bits / 16`` of the attention weights again in memory."""
    n = 0
    for _, module in model.named_modules():
        fused = getattr(module, "_yunshu_fused", None)
        if fused is None:
            continue
        if not bits:
            fused.side = None
            continue
        side = _Side(bits)
        side.add("fused", fused.weight)
        side.add("o_proj", module.o_proj.weight)
        for name in ("k_proj", "v_proj"):
            if name not in fused.bounds:
                side.add(name, getattr(module, name).weight)
        fused.side = side
        n += 1
    return n


def install(model: Any) -> int:
    """Own every attention module of the language model; the number swapped."""
    from mlx_vlm.models.inkling2.language import Attention, DecoderLayer

    core = range(0)
    n = 0
    layer_of: dict[int, int] = {}
    for _, module in model.named_modules():
        if isinstance(module, DecoderLayer):
            layer_of[id(module.self_attn)] = len(layer_of)
    for _, module in model.named_modules():
        if isinstance(module, Attention) and owned.own(module, SinkMaskAttention):
            n += 1
            loop = module.config.loop_config
            if loop is not None:
                core = range(loop.core_start, loop.core_end)
            at = layer_of.get(id(module))
            if at is not None:
                fuse_projections(module, module.is_sliding and at not in core)
    return n
