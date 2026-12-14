"""MiniMax-H3 text conditioner for a text-only request: the first 50 decoder layers of Qwen3-VL-32B (hidden 5120,
64 heads / 8 KV heads, head_dim 128, q/k RMSNorm), returning the *un-normalised* hidden state after layer 50.

For text rows Qwen3-VL's interleaved mRoPE carries the same position on all three axes, which is plain rotary
(non-traditional, theta 5e6) over the 128-channel head, so no multimodal position machinery is needed. The vision tower
in the checkpoint is only for reference-image / video conditioning and is not loaded here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn

from .tensors import load_tensors_with_metadata


@dataclass(frozen=True)
class TextConfig:
    hidden: int = 5120
    layers: int = 50
    heads: int = 64
    kv_heads: int = 8
    head_dim: int = 128
    ffn: int = 25600
    vocab: int = 151936
    rope_theta: float = 5_000_000.0
    eps: float = 1e-6


class Attention(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)
        self.q_norm = nn.RMSNorm(c.head_dim, eps=c.eps)
        self.k_norm = nn.RMSNorm(c.head_dim, eps=c.eps)

    def __call__(self, x: mx.array) -> mx.array:
        c = self.c
        s = x.shape[0]
        q = self.q_proj(x).reshape(s, c.heads, c.head_dim)
        k = self.k_proj(x).reshape(s, c.kv_heads, c.head_dim)
        v = self.v_proj(x).reshape(s, c.kv_heads, c.head_dim)
        q = mx.fast.rms_norm(q, self.q_norm.weight, c.eps)
        k = mx.fast.rms_norm(k, self.k_norm.weight, c.eps)
        q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
        q = mx.fast.rope(
            q, c.head_dim, traditional=False, base=c.rope_theta, scale=1.0, offset=0
        )
        k = mx.fast.rope(
            k, c.head_dim, traditional=False, base=c.rope_theta, scale=1.0, offset=0
        )
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=c.head_dim**-0.5, mask="causal"
        )
        return self.o_proj(out[0].transpose(1, 0, 2).reshape(s, -1))


class MLP(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden, c.ffn, bias=False)
        self.up_proj = nn.Linear(c.hidden, c.ffn, bias=False)
        self.down_proj = nn.Linear(c.ffn, c.hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.eps = c.eps
        self.self_attn = Attention(c)
        self.mlp = MLP(c)
        self.input_layernorm = nn.RMSNorm(c.hidden, eps=c.eps)
        self.post_attention_layernorm = nn.RMSNorm(c.hidden, eps=c.eps)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(
            mx.fast.rms_norm(x, self.input_layernorm.weight, self.eps)
        )
        return x + self.mlp(
            mx.fast.rms_norm(x, self.post_attention_layernorm.weight, self.eps)
        )


class Inner(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab, c.hidden)
        self.layers = [Layer(c) for _ in range(c.layers)]


class TextEncoder(nn.Module):
    def __init__(self, c: TextConfig | None = None):
        super().__init__()
        self.c = c or TextConfig()
        self.model = Inner(self.c)

    def __call__(self, token_ids: mx.array) -> mx.array:
        """(S,) int32 -> (S, hidden) hidden state after the last (50th) layer, no final norm."""
        x = self.model.embed_tokens(token_ids)
        for layer in self.model.layers:
            x = layer(x)
            mx.eval(x)  # keep the lazy graph one layer deep
        return cast("mx.array", x)


def load_text_encoder(
    path: str | Path, c: TextConfig | None = None, *, materialise: bool = True
) -> TextEncoder:
    weights, meta = load_tensors_with_metadata(path)
    # text decoder only: the vision tower (``visual.*``) serves reference conditioning, not this task
    weights = {k: v for k, v in weights.items() if k.startswith("model.")}
    packed = {k[: -len(".scales")] for k in weights if k.endswith(".scales")}
    model = TextEncoder(c)
    nn.quantize(
        model,
        group_size=int(meta["quantization.group_size"]),
        bits=int(meta["quantization.bits"]),
        class_predicate=lambda p, _m: p in packed,
    )
    model.load_weights(list(weights.items()), strict=True)
    if materialise:
        mx.eval(model.parameters())
    return model


def load_tokenizer(path: str | Path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))

    def encode(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False).ids)

    return encode
