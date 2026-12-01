"""GQA attention with per-head q_norm / k_norm before rotary (MODM M-6 ``qk_norm_gqa``).

Qwen3, Gemma-3 text, GLM4-MoE style attention on ragged slot KV. The module's own ``q_norm`` / ``k_norm`` objects
are called (never re-implemented: Gemma's ``1 + w`` convention stays inside them). RMSNorm reduces over the head
dim only, so norming the projection output viewed as ``[..., heads, D]`` is the same arithmetic as norming the
``[B, T, H, D]`` heads before the transpose; the rest is ``slot_attention`` unchanged (bf16 per-position stock sdpa,
int8 ragged kernel), reached through a row-exact linear wrapper that norms the q and k projections.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar, Self

from .attn_plain import head_counts
from .kv import slot_attention
from .protocol import Invariance, KVSpec
from .registry import register


class QKNormGQA:
    kind: ClassVar[str] = "qk_norm_gqa"
    invariance: ClassVar[Invariance] = Invariance(False)
    computes: ClassVar[frozenset[str]] = frozenset(
        ("q_norm", "k_norm")
    )  # the self-check refuses a module with any other sub-module (v_norm ...)

    def __init__(self, module: Any, index: int = 0):
        # nn.Module is a dict: a parameterless RoPE is falsy, so test for None, never truthiness
        rope = getattr(module, "rope", None)
        if rope is None:
            rope = getattr(module, "rotary_emb", None)
        if rope is None:
            raise ValueError(
                "qk_norm_gqa: the attention has neither rope nor rotary_emb"
            )
        for name in ("q_norm", "k_norm"):
            if getattr(module, name, None) is None:
                raise ValueError(f"qk_norm_gqa: the attention has no {name}")
        h, hkv = head_counts(module)
        self.module = module
        self.index = int(index)
        self.head_dim = int(module.q_proj.weight.shape[0]) // h
        self._hkv = hkv
        # the attribute surface slot_attention reads, spelled the one way
        self._attn = SimpleNamespace(
            n_heads=h,
            n_kv_heads=hkv,
            q_proj=module.q_proj,
            k_proj=module.k_proj,
            v_proj=module.v_proj,
            o_proj=module.o_proj,
            rope=rope,
            scale=module.scale,
        )

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        return cls(module, index)

    def __call__(self, x: Any, spans: Any, lane: Any, cache: Any) -> Any:
        q_proj, k_proj = self.module.q_proj, self.module.k_proj
        q_norm, k_norm = self.module.q_norm, self.module.k_norm
        d = self.head_dim

        def linear(lin: Any, h: Any) -> Any:
            out = lane(lin, h)
            norm = q_norm if lin is q_proj else k_norm if lin is k_proj else None
            if norm is None:
                return out
            return norm(out.reshape(*out.shape[:-1], -1, d)).reshape(out.shape)

        return slot_attention(self._attn, x, self.index, spans, cache, linear, False)

    def takes_position_embeddings(self) -> bool:
        """Whether the module rotates with a multimodal rotary the staged block computes (so the layer's ``position_embeddings`` can reach ``native``)."""
        from .attn_stages import staged_for

        try:
            return bool(staged_for(self).mrope)
        except (AttributeError, ValueError):
            return False

    def native(
        self,
        x: Any,
        mask: Any = None,
        cache: Any = None,
        shared_kv: Any = None,
        offset: Any = None,
        position_ids: Any = None,
        position_embeddings: Any = None,
    ) -> Any:
        """The model's own per-row call: the staged block's arithmetic (q / k norms before rope) over the module's own parts. The keywords are
        exactly the staged block's (not ``**kw``): BlockedAttention reads this signature to decide whether a layer's keywords fit, and a catch-all
        here let Qwen3-Omni's ``position_embeddings`` through to a call that rejects it (every request failed)."""
        from .attn_stages import staged_for

        return staged_for(self).native(
            x,
            mask,
            cache,
            shared_kv=shared_kv,
            offset=offset,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )

    def native_rows(
        self,
        x: Any,
        masks: list,
        caches: list,
        shared_kvs: list,
        offsets: list,
        position_ids: list | None = None,
        position_embeddings: list | None = None,
    ) -> Any:
        """``native`` for R decode rows stacked on the batch axis (the staged block's arithmetic)."""
        from .attn_stages import staged_for

        return staged_for(self).native_rows(
            x,
            masks,
            caches,
            shared_kvs,
            offsets,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )

    def kv_spec(self) -> KVSpec:
        return KVSpec("slot_ragged", self._hkv, self.head_dim)


register("attention", QKNormGQA)
