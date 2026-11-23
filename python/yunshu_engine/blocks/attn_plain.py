"""Plain GQA attention block (MODM M-6 ``plain_gqa``): a thin class over ``blocks.kv.slot_attention``.

Llama / Qwen2 style attention (q/k/v/o projections, rotary on the heads, no per-head norm) on ragged slot KV. The
arithmetic is ``slot_attention`` unchanged, so the block is bit-identical to the dense decode it replaces.
"""

from __future__ import annotations

from typing import Any, ClassVar, Self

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

    def kv_spec(self) -> KVSpec:
        _, hkv = head_counts(self.module)
        h, _ = head_counts(self.module)
        return KVSpec("slot_ragged", hkv, int(self.module.q_proj.weight.shape[0]) // h)


register("attention", PlainGQA)
