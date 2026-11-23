"""``routed_moe`` MLP block (MODM M-6): router + routed experts (+ shared experts) of a sparse MoE layer.

Covers every module with a ``switch_mlp`` (GLM-5 noaux_tc sigmoid grouped top-k, DeepSeek-V3/V4, Qwen3-MoE softmax
top-k): the module's own gate / ``switch_mlp`` / shared experts run in its own order through ``RoutedMoE.packed``,
one call per segment, so an expert matmul never groups tokens of two rows and a row's bits do not depend on its
neighbours. Router arithmetic is not re-implemented here.
"""

from __future__ import annotations

from typing import Any, ClassVar

import mlx.core as mx

from .mlp import RoutedMoE
from .protocol import Invariance
from .registry import register


def _segments(spans: Any, n: int) -> list[tuple[int, int]]:
    """Token segments of the packed ``[n, D]`` input: an explicit ``[(start, end)]`` list, a ``KVPlan``-like object
    with ``.T`` tokens per row, or None (one segment)."""
    if spans is None:
        return [(0, n)]
    t = getattr(spans, "T", None)
    if t is not None:
        return [(s, min(s + t, n)) for s in range(0, n, t)]
    return [(int(s), int(e)) for s, e in spans]


class RoutedMoEBlock:
    kind: ClassVar[str] = "routed_moe"
    invariance: ClassVar[Invariance] = Invariance(False)

    def __init__(self, module: Any, index: int = 0) -> None:
        self.moe = RoutedMoE(module)
        self.index = index

    @classmethod
    def bind(cls, module: Any, cfg: Any = None, index: int = 0) -> RoutedMoEBlock:
        if not hasattr(module, "switch_mlp"):
            raise TypeError("routed_moe needs a module with a switch_mlp")
        return cls(module, index)

    def __call__(self, x2d: mx.array, spans: Any = None, lane: Any = None) -> mx.array:
        """``x2d`` ``[N, D]`` (pre-normed) -> MLP output ``[N, D]``."""
        out: mx.array = self.moe.packed(x2d[None], _segments(spans, x2d.shape[0]), [])
        return out[0]


register("mlp", RoutedMoEBlock)
