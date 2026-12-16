# Upstream (derived): yuhuanstudio/Yunmo-Next-1B-Instruct (Apache-2.0) code/yunmo_next/{model,attention,attn_res,reference_recurrent,config}.py @ 9b7a63c5
"""Yunmo-Next (KDA / sliding + global GQA hybrid with Attention Residual) as an mlx-lm style text model.

Ported from the checkpoint's own PyTorch package (``code/yunmo_next``: ``model.py``, ``attention.py``,
``attn_res.py``, ``reference_recurrent.py``, ``config.py``; Apache-2.0, yuhuanstudio/Yunmo-Next-1B-*). The
reference forward is the plain (non two-phase) form of the depth read: ``softmax`` over the completed block
outputs plus the live partial block, which the two-phase schedule only reorders. Cache per layer: global GQA
-> ``KVCache``, local GQA -> ``RotatingKVCache(window)``, KDA -> ``ArraysCache(2)`` (conv tail of q|k|v, delta
state).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs, create_attention_mask
from mlx_lm.models.cache import KVCache


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "yunmo_next"
    vocab_size: int = 65536
    hidden_size: int = 1024
    intermediate_size: int = 3648
    num_hidden_layers: int = 60
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    recurrent_period: int = 4
    recurrent_num_heads: int = 8
    recurrent_head_dim: int = 128
    recurrent_expand_v: float = 1.0
    short_conv_size: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    attention_head_dim: int = 128
    attention_window: int = 2048
    global_attention_stride: int = 3
    attn_res_block_size: int = 6
    attn_res_cell_echo_bias: bool = True
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1.0e7

    @property
    def rotary_dim(self) -> int:
        return int(self.attention_head_dim * self.partial_rotary_factor)

    @property
    def sublayers_per_block(self) -> int:
        return min(self.attn_res_block_size, 2 * self.num_hidden_layers)

    def is_attention_layer(self, i: int) -> bool:
        return i % self.recurrent_period == 0

    def is_global_layer(self, i: int) -> bool:
        return (
            self.is_attention_layer(i)
            and (i // self.recurrent_period + 1) % self.global_attention_stride == 0
        )

    @property
    def mlp_widths(self) -> tuple[int, ...]:
        """Physical SwiGLU width per layer (cell-phase cosine schedule, nearest 16)."""
        start = 3 * self.intermediate_size // 2
        end = self.intermediate_size // 2
        cell = tuple(
            int(
                math.floor(
                    (
                        end
                        + (start - end)
                        / 2
                        * (1 + math.cos(math.pi * p / (self.recurrent_period - 1)))
                    )
                    / 16
                    + 0.5
                )
            )
            * 16
            for p in range(self.recurrent_period)
        )
        return cell * (self.num_hidden_layers // self.recurrent_period)


def _l2n(x: mx.array, eps: float = 1e-6) -> mx.array:
    """FLA's L2 normalisation (sum over the head dim), in fp32."""
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + eps)


class GatedAttention(nn.Module):
    def __init__(self, a: ModelArgs, layer_idx: int):
        super().__init__()
        self.a = a
        self.is_global = a.is_global_layer(layer_idx)
        h, kv, d = a.num_attention_heads, a.num_key_value_heads, a.attention_head_dim
        self.q_proj = nn.Linear(a.hidden_size, h * d * 2, bias=False)
        self.k_proj = nn.Linear(a.hidden_size, kv * d, bias=False)
        self.v_proj = nn.Linear(a.hidden_size, kv * d, bias=False)
        self.o_proj = nn.Linear(h * d, a.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(d, eps=a.rms_norm_eps)
        self.k_norm = nn.RMSNorm(d, eps=a.rms_norm_eps)

    def __call__(self, x: mx.array, mask: Any, cache: Any) -> mx.array:
        a = self.a
        B, T, _ = x.shape
        h, kv, d = a.num_attention_heads, a.num_key_value_heads, a.attention_head_dim
        q, gate = mx.split(self.q_proj(x).reshape(B, T, h, d * 2), 2, axis=-1)
        k = self.k_proj(x).reshape(B, T, kv, d)
        v = self.v_proj(x).reshape(B, T, kv, d).transpose(0, 2, 1, 3)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        off = cache.offset if cache is not None else 0
        q = mx.fast.rope(
            q, a.rotary_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=off
        )
        k = mx.fast.rope(
            k, a.rotary_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=off
        )
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=d**-0.5, mask=mask)
        o = o.transpose(0, 2, 1, 3).reshape(B, T, h * d)
        return self.o_proj(o * mx.sigmoid(gate.reshape(B, T, h * d)))


class _DWConv(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.weight = mx.zeros((channels, 1, width))
        self.width = width

    def __call__(self, full: mx.array, T: int) -> mx.array:
        w = self.weight[:, 0, :]  # [C, W]
        out = full[:, 0:T] * w[:, 0]
        for j in range(1, self.width):
            out = out + full[:, j : j + T] * w[:, j]
        return out


class _GatedNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        n = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (
            n * self.weight.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
        ).astype(x.dtype)


class KimiDeltaAttention(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.a = a
        H, D = a.recurrent_num_heads, a.recurrent_head_dim
        self.H, self.D = H, D
        dim = H * D
        self.q_proj = nn.Linear(a.hidden_size, dim, bias=False)
        self.k_proj = nn.Linear(a.hidden_size, dim, bias=False)
        self.v_proj = nn.Linear(a.hidden_size, dim, bias=False)
        self.q_conv1d = _DWConv(dim, a.short_conv_size)
        self.k_conv1d = _DWConv(dim, a.short_conv_size)
        self.v_conv1d = _DWConv(dim, a.short_conv_size)
        self.f_proj = [
            nn.Linear(a.hidden_size, D, bias=False),
            nn.Linear(D, dim, bias=False),
        ]
        self.b_proj = nn.Linear(a.hidden_size, H, bias=False)
        self.A_log = mx.zeros((H,))
        self.dt_bias = mx.zeros((dim,))
        self.g_proj = [
            nn.Linear(a.hidden_size, D, bias=False),
            nn.Linear(D, dim, bias=True),
        ]
        self.o_norm = _GatedNorm(D, a.rms_norm_eps)
        self.o_proj = nn.Linear(dim, a.hidden_size, bias=False)

    def __call__(self, x: mx.array, cache: Any) -> mx.array:
        B, T, _ = x.shape
        H, D = self.H, self.D
        W = self.a.short_conv_size
        dim = H * D
        conv_state = None if cache is None else cache[0]
        state = None if cache is None else cache[1]
        if conv_state is None:
            conv_state = mx.zeros((B, W - 1, 3 * dim), dtype=x.dtype)
        raw = mx.concatenate([self.q_proj(x), self.k_proj(x), self.v_proj(x)], axis=-1)
        full = mx.concatenate([conv_state, raw], axis=1)
        if cache is not None:
            cache[0] = full[:, -(W - 1) :]
        q = nn.silu(self.q_conv1d(full[..., :dim], T))
        k = nn.silu(self.k_conv1d(full[..., dim : 2 * dim], T))
        v = nn.silu(self.v_conv1d(full[..., 2 * dim :], T))
        q = _l2n(q.reshape(B, T, H, D)) * (D**-0.5)
        k = _l2n(k.reshape(B, T, H, D))
        v = v.reshape(B, T, H, D).astype(mx.float32)
        raw_gate = self.f_proj[1](self.f_proj[0](x)).reshape(B, T, H, D)
        gate_in = raw_gate.astype(mx.float32) + self.dt_bias.astype(mx.float32).reshape(
            1, 1, H, D
        )
        log_decay = -mx.exp(self.A_log.astype(mx.float32)).reshape(1, 1, H, 1) * (
            nn.softplus(gate_in)
        )
        decay = mx.exp(log_decay)
        beta = mx.sigmoid(self.b_proj(x)).astype(mx.float32)
        if state is None:
            state = mx.zeros((B, H, D, D), dtype=mx.float32)
        outs = []
        for t in range(T):
            kt = k[:, t]
            state = state * decay[:, t][..., None]
            pred = mx.sum(kt[..., None] * state, axis=2)
            resid = v[:, t] - pred
            state = (
                state + (beta[:, t][..., None] * kt)[..., None] * resid[:, :, None, :]
            )
            outs.append(mx.sum(q[:, t][..., None] * state, axis=2))
        if cache is not None:
            cache[1] = state
        out = mx.stack(outs, axis=1).astype(x.dtype)
        gate = self.g_proj[1](self.g_proj[0](x)).reshape(B, T, H, D)
        out = self.o_norm(out, gate).reshape(B, T, dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, width, bias=False)
        self.up_proj = nn.Linear(hidden, width, bias=False)
        self.down_proj = nn.Linear(width, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DepthRouter(nn.Module):
    """Low-rank depth read: softmax over sources of <query, rmsnorm(last 64 channels)> (+ Cell-Echo bias)."""

    def __init__(self, hidden: int, eps: float, preferred: int | None = None):
        super().__init__()
        self.key_dim = min(64, hidden)
        self.query = mx.zeros((self.key_dim,))
        self.key_norm = nn.RMSNorm(self.key_dim, eps=eps)
        self.preferred = preferred
        if preferred is not None:
            self.source_bias = mx.zeros(())

    def read(self, keys: list[mx.array], sources: list[mx.array]) -> mx.array:
        """``keys[s]`` is the weightless rms-normalised key of ``sources[s]`` ([B, T, 64])."""
        eff = (self.query * self.key_norm.weight).astype(keys[0].dtype)
        logits = mx.stack([k @ eff for k in keys], axis=0).astype(mx.float32)
        if self.preferred is not None and self.preferred < len(keys):
            one_hot = mx.arange(len(keys)) == self.preferred
            logits = logits + (
                one_hot.astype(mx.float32) * self.source_bias.astype(mx.float32)
            ).reshape(-1, 1, 1)
        w = mx.softmax(logits, axis=0)
        out = mx.zeros_like(sources[0])
        for i, s in enumerate(sources):
            out = out + w[i].astype(s.dtype)[..., None] * s
        return out


class _Routers(nn.Module):
    def __init__(self, a: ModelArgs, echo_source: int | None):
        super().__init__()
        self.pre_mixer = DepthRouter(a.hidden_size, a.rms_norm_eps, echo_source)
        self.pre_mlp = DepthRouter(a.hidden_size, a.rms_norm_eps)


class Block(nn.Module):
    def __init__(self, a: ModelArgs, i: int, echo_source: int | None):
        super().__init__()
        self.is_attn = a.is_attention_layer(i)
        self.is_global = a.is_global_layer(i)
        self.input_norm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.post_mixer_norm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.mixer = GatedAttention(a, i) if self.is_attn else KimiDeltaAttention(a)
        self.mlp = SwiGLU(a.hidden_size, a.mlp_widths[i])
        self.depth_routers = _Routers(a, echo_source)


class YunmoNextModel(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.a = a
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        bs, period = a.sublayers_per_block, a.recurrent_period
        echo: dict[int, int] = {}
        if a.attn_res_cell_echo_bias:
            for cell_start in range(0, a.num_hidden_layers, period):
                echo[cell_start + period - 1] = 1 + (2 * cell_start) // bs
        self.layers = [Block(a, i, echo.get(i)) for i in range(a.num_hidden_layers)]
        self.final_depth_router = DepthRouter(a.hidden_size, a.rms_norm_eps)
        self.norm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)

    def __call__(
        self,
        ids: mx.array,
        cache: list | None = None,
        embeds: mx.array | None = None,
    ) -> mx.array:
        a = self.a
        x = self.embed_tokens(ids) if embeds is None else embeds
        cache = cache if cache is not None else [None] * len(self.layers)
        bs = a.sublayers_per_block
        kd = min(64, a.hidden_size)

        def key_of(s: mx.array) -> mx.array:
            return mx.fast.rms_norm(s[..., -kd:], None, a.rms_norm_eps)

        done = [x]
        keys = [key_of(x)]
        partial: mx.array | None = None
        sub = 0

        def read(router: DepthRouter) -> mx.array:
            srcs, ks = list(done), list(keys)
            if partial is not None:
                srcs.append(partial)
                ks.append(key_of(partial))
            return router.read(ks, srcs)

        def add(delta: mx.array) -> None:
            nonlocal partial, sub
            partial = delta if partial is None else partial + delta
            sub += 1
            if sub % bs == 0:
                done.append(partial)
                keys.append(key_of(partial))
                partial = None

        for i, layer in enumerate(self.layers):
            h = layer.input_norm(read(layer.depth_routers.pre_mixer))
            c = cache[i]
            if layer.is_attn:
                win = None if layer.is_global else a.attention_window
                mask = create_attention_mask(h, c, window_size=win)
                add(layer.mixer(h, mask, c))  # type: ignore[call-arg]  # GatedAttention on attention layers
            else:
                add(layer.mixer(h, c))  # type: ignore[call-arg]  # KimiDeltaAttention on the others
            h = layer.post_mixer_norm(read(layer.depth_routers.pre_mlp))
            add(layer.mlp(h))
        return cast(mx.array, self.norm(read(self.final_depth_router)))


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = YunmoNextModel(args)

    def __call__(
        self,
        inputs: mx.array,
        cache: list | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = self.model(inputs, cache, input_embeddings)
        return cast(mx.array, self.model.embed_tokens.as_linear(h))

    @property
    def layers(self) -> list:
        return self.model.layers

    def make_cache(self) -> list:
        # the prefix cache (APC) snapshots and restores mlx-vlm's ring and array caches (``meta_state``); same arithmetic
        from mlx_vlm.models.cache import ArraysCache, RotatingKVCache

        out: list = []
        for i in range(self.args.num_hidden_layers):
            if not self.args.is_attention_layer(i):
                out.append(ArraysCache(size=2))
            elif self.args.is_global_layer(i):
                out.append(KVCache())
            else:
                out.append(RotatingKVCache(max_size=self.args.attention_window))
        return out

    def sanitize(self, weights: dict) -> dict:
        # the bf16 file names tensors ``model.*``; the fp32 export drops the prefix
        if any(k.startswith("model.") for k in weights):
            return dict(weights)
        return {f"model.{k}": v for k, v in weights.items()}
