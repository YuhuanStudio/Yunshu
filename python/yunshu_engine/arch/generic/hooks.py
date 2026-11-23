"""Generic-layer install hooks: the families without an arch package keep the model's own prefill."""

from __future__ import annotations

from ..manifest import LoadHooks

# Split-invariant prefill was built for the generic families (projections padded to the stock full-chunk floor, 64-row
# checkpoints) and deleted on measurement 2026-11-24: sliding-window (gemma4) warm TTFT +36% at 8K for ~1% cold gain, routed
# MoE (glm5) warm TTFT 6-40x slower (tail rows padded to the floor read the streamed experts) for 18-38% faster cold. The
# generic layer runs the model's own stock forward.


class GenericHooks(LoadHooks):
    """The hooks of every family without its own arch package (``registry.load_hooks`` falls back to them)."""
