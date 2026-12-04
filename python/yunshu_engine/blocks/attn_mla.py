"""``mla_attention``: DeepSeek-V3 / GLM-5 multi-head latent attention on ragged slot KV (decode rows).

The stored key is the latent: ``kv_lora_rank`` normed latent columns followed by ``qk_rope_head_dim`` rotary columns,
one head, in the slot buffer ``cache.k[i]`` (``[S, 1, CAP, latent_dim]``); the value buffer is not used (the latent is
both key and value in the absorbed form), so it is released after allocation.

Every window position is the module's own one-token (absorbed) decode: ``embed_q`` folds into the query, scores are
``q_pe . k_pe`` (additive mask) plus ``q_nope' . latent``, the output is ``unembed_out`` of the weighted latent. The two
per-head matmuls (``embed_q`` / ``unembed_out``) are issued for one (row, position) at a time, the one-row arithmetic of
the module's L == 1 forward, so a row's bits do not depend on the batch. The module's cold-prefill (materialized K/V) and
absorbed forms are different arithmetic: the block always runs the absorbed one, which is what a decode step is.

A sparse layer (the module has a non-None ``indexer``) asks ``registry.get("kv", "mla_latent_indexed")`` for its
selection: ``block(x, spans, lane, cache, qr=qr)`` -> key indices ``[B*T, k]`` int32, -1 padded (dense when a row has at most k keys). Without
that block the layer attends over every latent position.

Integration notes for the indexer (kv_indexed): (1) the block passes ``qr`` (the q-lora residual, after ``q_a_layernorm``)
to the indexer, as upstream's ``LatentIndexer`` takes it; (2) the indexer keeps its own keys, so it needs its own Slots
layer index (it writes ``cache.k[index]`` too), distinct from this block's ``index``; (3) when the key count is <= topk
the selection is None / all keys: dense attention (upstream returns None); ``_decode_position`` also treats a selection
as long as the key count as dense.
Slices of the slot buffer are made contiguous before the matmul / sdpa: a strided operand takes a different CPU kernel
and the bits differ from the module's own contiguous cache slices.
"""

from __future__ import annotations

from typing import Any, ClassVar

import mlx.core as mx

from . import registry
from .kv import _scatter_rows
from .protocol import Invariance, KVSpec


def _decode_position(mod: Any, q_nope, q_pe, latent, k_pe, mask_idx=None):
    """One position's absorbed attention: ``q_nope`` [1, H, 1, nope], ``q_pe`` [1, H, 1, rope]; ``latent`` [1, 1, N, r],
    ``k_pe`` [1, 1, N, rope]. The module's own L == 1 decode arithmetic."""
    if mask_idx is not None and int(mask_idx.shape[-1]) < int(latent.shape[2]):
        # keys <= topk is dense attention (upstream's indexer returns None there); the selection is [1, 1, 1, k]
        idx = mask_idx.reshape(1, 1, -1, 1)
        latent = mx.take_along_axis(
            latent, mx.broadcast_to(idx, (1, 1, idx.shape[2], latent.shape[-1])), axis=2
        )
        k_pe = mx.take_along_axis(
            k_pe, mx.broadcast_to(idx, (1, 1, idx.shape[2], k_pe.shape[-1])), axis=2
        )
    pe_scores = (q_pe * mod.scale) @ k_pe.swapaxes(-1, -2)
    out = mx.fast.scaled_dot_product_attention(
        mod.embed_q(q_nope), latent, latent, scale=mod.scale, mask=pe_scores
    )
    return mod.unembed_out(out)


class MLAAttention:
    kind: ClassVar[str] = "mla_attention"
    invariance: ClassVar[Invariance] = Invariance(
        False,
        needs=("row_count_invariant_embed_q", "row_count_invariant_unembed_out"),
    )

    def __init__(self, module: Any, index: int = 0, indexed: Any = None):
        self.mod = module
        self.index = index
        self.indexed = indexed
        self.rank = int(module.kv_lora_rank)
        self.rope_dim = int(module.qk_rope_head_dim)

    @classmethod
    def bind(cls, module: Any, cfg: Any, index: int = 0) -> MLAAttention:
        indexed = None
        if getattr(module, "indexer", None) is not None:
            kv_cls: Any = registry.get("kv", "mla_latent_indexed")
            if kv_cls is not None:
                # the indexer keeps its own keys in the same Slots at layer index n_layers + index (the latent block
                # owns cache.k[index]); the owner builds Slots with 2 * n_layers entries when any layer is indexed
                n_layers = (
                    cfg.get("num_hidden_layers")
                    if isinstance(cfg, dict)
                    else getattr(cfg, "num_hidden_layers", None)
                )
                indexed = kv_cls.bind(module.indexer, cfg, int(n_layers or 0) + index)
        return cls(module, index, indexed)

    def kv_spec(self) -> KVSpec:
        return KVSpec("mla_latent", None, None, latent_dim=self.rank + self.rope_dim)

    def __call__(self, x: mx.array, spans: Any, lane: Any, cache: Any) -> mx.array:
        mod, i = self.mod, self.index
        B, T = len(spans.slots), spans.T
        H = int(mod.num_heads)
        if mod.q_lora_rank is None:
            qr = None
            q = lane(mod.q_proj, x)
        else:
            qr = mod.q_a_layernorm(lane(mod.q_a_proj, x))
            q = lane(mod.q_b_proj, qr)
        q = q.reshape(B, T, H, mod.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [mod.qk_nope_head_dim], axis=-1)
        compressed = lane(mod.kv_a_proj_with_mqa, x)
        compressed, k_pe = mx.split(compressed, [self.rank], axis=-1)
        k_pe = k_pe.reshape(B, T, 1, self.rope_dim).transpose(0, 2, 1, 3)
        latent = mod.kv_a_layernorm(compressed).reshape(B, 1, T, self.rank)
        offsets = spans.offsets
        if offsets is None:
            offsets = mx.array([int(n) for n in spans.n0], dtype=mx.int32)
        q_pe = mod.rope(q_pe, offset=offsets)
        k_pe = mod.rope(k_pe, offset=offsets)

        row = mx.concatenate([latent, k_pe], axis=-1)  # [B, 1, T, r + rope]
        cache._buf(i, row)
        k_buf = cache.k[i]
        assert k_buf is not None
        cache.v[i] = None  # the latent is key and value: no second buffer
        if B == 1:
            s, n = int(spans.slots[0]), int(spans.n0[0])
            k_buf[s : s + 1, :, n : n + T, :] = row
        else:
            cache.k[i] = k_buf = _scatter_rows(
                k_buf, spans.scatter_index(1, cache.cap), row
            )

        topk_rows = None
        if self.indexed is not None:
            # [B*T, k] int32 key positions per query row, -1 padded; qr is the q-lora residual the indexer scores with
            topk_rows = self.indexed(x, spans, lane, cache, qr=qr)
        rows_out = []
        for b in range(B):
            s0, n0 = int(spans.slots[b]), int(spans.n0[b])
            parts = []
            for j in range(T):
                n_j = n0 + j + 1
                keys = k_buf[s0 : s0 + 1, :, :n_j, :]
                select = None
                if topk_rows is not None and n_j > topk_rows.shape[-1]:
                    # upstream attends to all keys when there are no more than topk of them: dense, not a selection
                    select = topk_rows[b * T + j].reshape(1, 1, 1, -1)
                parts.append(
                    _decode_position(
                        mod,
                        q_nope[b : b + 1, :, j : j + 1],
                        q_pe[b : b + 1, :, j : j + 1],
                        mx.contiguous(keys[..., : self.rank]),
                        mx.contiguous(keys[..., self.rank :]),
                        select,
                    )
                )
            rows_out.append(parts[0] if T == 1 else mx.concatenate(parts, axis=2))
        out = rows_out[0] if B == 1 else mx.concatenate(rows_out)
        out = out.transpose(0, 2, 1, 3).reshape(B * T, -1)
        result: mx.array = lane(mod.o_proj, out)
        return result


registry.register("attention", MLAAttention)
