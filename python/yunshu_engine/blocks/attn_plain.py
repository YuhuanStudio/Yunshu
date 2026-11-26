"""Plain GQA attention block (MODM M-6 ``plain_gqa``): a thin class over ``blocks.kv.slot_attention``.

Llama / Qwen2 style attention (q/k/v/o projections, rotary on the heads, no per-head norm) on ragged slot KV. The
arithmetic is ``slot_attention`` unchanged, so the block is bit-identical to the dense decode it replaces.
"""

from __future__ import annotations

from typing import Any, ClassVar, Self

from .dense_math import merge_heads
from .kv import slot_attention
from .protocol import Invariance, KVSpec
from .registry import register


def head_counts(module: Any) -> tuple[int, int]:
    """(query heads, KV heads) from the module's own attributes (either upstream spelling)."""
    h = getattr(module, "n_heads", None) or module.num_attention_heads
    hkv = getattr(module, "n_kv_heads", None) or module.num_key_value_heads
    return int(h), int(hkv)


class PlainGQA:
    kind: ClassVar[str] = "plain_gqa"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, module: Any, index: int = 0):
        self.module = module
        self.index = int(index)

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        return cls(module, index)

    def __call__(self, x: Any, spans: Any, lane: Any, cache: Any) -> Any:
        return slot_attention(self.module, x, self.index, spans, cache, lane, False)

    def native(self, x: Any, mask: Any = None, cache: Any = None) -> Any:
        """The model's own per-row call convention (``module(x, mask, cache)``), same arithmetic as the module's forward
        (mlx-lm ``Attention.__call__``) over the module's own projections, rope and native cache."""
        from mlx_lm.models.base import scaled_dot_product_attention

        m = self.module
        b, n, _ = x.shape
        q, k, v = m.q_proj(x), m.k_proj(x), m.v_proj(x)
        h, hkv = head_counts(m)
        q = q.reshape(b, n, h, -1).transpose(0, 2, 1, 3)
        k = k.reshape(b, n, hkv, -1).transpose(0, 2, 1, 3)
        v = v.reshape(b, n, hkv, -1).transpose(0, 2, 1, 3)
        if cache is not None:
            q = m.rope(q, offset=cache.offset)
            k = m.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
        else:
            q = m.rope(q)
            k = m.rope(k)
        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=m.scale, mask=mask
        )
        return m.o_proj(merge_heads(out))

    def kv_spec(self) -> KVSpec:
        _, hkv = head_counts(self.module)
        h, _ = head_counts(self.module)
        return KVSpec("slot_ragged", hkv, int(self.module.q_proj.weight.shape[0]) // h)


register("attention", PlainGQA)
