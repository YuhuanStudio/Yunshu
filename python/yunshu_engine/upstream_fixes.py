# Patches upstream (MIT): mlx-vlm hy_v4/indexer.py _partition_scores (Blaizzy/mlx-vlm 0.8.1; tracked in vendor.json).
"""Fixes to upstream model code that a served model depends on, applied at load (each registered in vendor.json ``patches``).

Every entry is the smallest replacement that makes the upstream function correct; it is installed only when the upstream symbol
still has the code we pinned (``source_sha256``), so an upstream fix retires it by failing the pin check instead of silently stacking.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_installed: set[str] = set()


def install_indexer_topk() -> bool:
    """mlx-vlm's hy_v4 sparse indexer selects its top-k inside ``mx.compile(shapeless=True)`` with ``argpartition(kth=-top_k)``.

    A shapeless graph keeps the ``kth`` it was first traced with (the negative index is made positive against the traced length), so at
    any other cache length it partitions at the wrong position: the returned "top-k" is not the top k, and which set it is depends on the
    first length the process ever saw (a plain generate and the engine, whose load probe traces other lengths first, disagree). The
    replacement is the same arithmetic without the compile (a handful of small ops per layer per step)."""
    if "hy_v4.indexer" in _installed:
        return False
    try:
        from mlx_vlm.models.hy_v4 import indexer
    except ImportError:
        return False
    import mlx.core as mx

    def _partition_scores(top_k, masked):
        def partition(q, k, weights, mask=None):
            scores = q @ k.swapaxes(-1, -2)
            scores = mx.maximum(scores, 0)
            scores = scores * weights.swapaxes(-1, -2)[..., None]
            scores = scores.sum(axis=1, keepdims=True)
            if masked:
                scores = mx.where(mask, scores, -float("inf"))
            return mx.argpartition(scores, kth=scores.shape[-1] - top_k, axis=-1)

        return partition

    _partition_scores.yunshu_fix = True  # type: ignore[attr-defined]
    indexer._partition_scores = _partition_scores
    _installed.add("hy_v4.indexer")
    logger.info("hy_v4 indexer: top-k selection without the shapeless compile (its negative kth is fixed at the first traced length)")
    return True


def install_for(model_type: object) -> list[str]:
    """Install the fixes the architecture ``model_type`` needs (before its classes run)."""
    done = []
    if model_type == "hy_v4" and install_indexer_topk():
        done.append("hy_v4.indexer")
    return done
