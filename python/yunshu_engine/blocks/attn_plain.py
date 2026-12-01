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

_Q_HEADS = ("n_heads", "num_heads", "num_attention_heads", "n_head")
_KV_HEADS = ("n_kv_heads", "num_kv_heads", "num_key_value_heads", "n_kv_head", "n_kv")


def _first_int(module: Any, names: tuple[str, ...]) -> int | None:
    for name in names:
        v = getattr(module, name, None)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


def head_counts(module: Any) -> tuple[int, int]:
    """(query heads, KV heads) from the module's own attributes (every upstream spelling), else from the projection widths
    over its head dimension. Raises ``AttributeError`` when neither says (the plan then keeps the upstream forward)."""
    h, hkv = _first_int(module, _Q_HEADS), _first_int(module, _KV_HEADS)
    if h is None or hkv is None:
        hd = _first_int(module, ("head_dim",))
        if hd:
            for proj, current in (("q_proj", h), ("k_proj", hkv)):
                weight = getattr(getattr(module, proj, None), "weight", None)
                if weight is not None and current is None:
                    width = int(weight.shape[0])
                    if proj == "q_proj":
                        h = width // hd
                    else:
                        hkv = width // hd
    if h is None or hkv is None:
        raise AttributeError(
            f"{type(module).__name__}: head counts not found (neither attributes nor projection widths)"
        )
    return int(h), int(hkv)


class PlainGQA:
    kind: ClassVar[str] = "plain_gqa"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, module: Any, index: int = 0):
        self.module = module
        self.index = int(index)

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> Self:
        if (
            getattr(module, "scale", None) is None
        ):  # native reads it: a module that scales inside its forward keeps that forward
            raise AttributeError(f"{type(module).__name__}: no `scale` attribute")
        head_counts(
            module
        )  # a module the block cannot read fails the bind (the plan keeps the upstream forward), not a request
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
        """``native`` for R decode rows stacked on the batch axis: the staged block's arithmetic over the module's own parts (plain GQA is its no-stage case)."""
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
        _, hkv = head_counts(self.module)
        h, _ = head_counts(self.module)
        return KVSpec("slot_ragged", hkv, int(self.module.q_proj.weight.shape[0]) // h)


register("attention", PlainGQA)
