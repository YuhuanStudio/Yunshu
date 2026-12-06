"""Generic-layer install hooks: the families without an arch package keep the model's own prefill."""

from __future__ import annotations

from ..manifest import LoadHooks

# Split-invariant prefill was built for the generic families (projections padded to the stock full-chunk floor, 64-row
# checkpoints) and deleted on measurement 2026-11-24: sliding-window (gemma4) warm TTFT +36% at 8K for ~1% cold gain, routed
# MoE (glm5) warm TTFT 6-40x slower (tail rows padded to the floor read the streamed experts) for 18-38% faster cold. The
# generic layer runs the model's own stock forward.


class GenericHooks(LoadHooks):
    """The hooks of every family without its own arch package (``registry.load_hooks`` falls back to them)."""

    def prefill_window_layers(self, lm) -> int | None:
        """Gemma-4 / Gemma-3n: the KV-shared layers (the last ``num_kv_shared_layers``) own no cache, and a prompt chunk that asks for no
        logits never computes them (the stock path evaluates only the caches).  Forcing their hidden states per layer made that dead
        work live: gemma-4-e4b cold TTFT 8K 1.75 -> 3.05 s, 32K 8.85 -> 16.7 s.  The window covers the layers before them."""
        inner = getattr(lm, "model", None)
        first = getattr(inner, "first_kv_shared_layer_idx", None)
        if {"gemma4", "gemma3n"} & set(type(lm).__module__.split(".")):
            return int(first) if first else None
        return None
