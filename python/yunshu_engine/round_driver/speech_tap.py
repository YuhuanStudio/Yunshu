"""The Thinker hidden states a speech (Talker) row needs, collected while the row prefills on the generic layer.

Qwen3-Omni's Talker reads the Thinker's accept-layer hidden states only at the audio / image / video token positions
of the prompt (``_get_talker_user_parts``); every other position, and every generated token, uses its embedding. So the
tap is a prefill-only collector keyed by those absolute prompt positions. The upstream language model returns the layer
through ``output_hidden_state_idx`` as ``out.hidden_states`` of shape [1, T, D].
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx


class SpeechTap:
    """Collects ``layer_idx`` hidden rows at ``positions`` (sorted absolute prompt indices) across prefill spans."""

    def __init__(self, layer_idx: int, positions: list[int]):
        self.layer_idx = layer_idx
        self.positions = sorted(positions)
        self._rows: dict[int, mx.array] = {}

    @property
    def needs_full_prefill(self) -> bool:
        """True when a prompt prefix restored from the prefix cache would miss tap rows (they are not cached)."""
        return bool(self.positions)

    def kwargs(self) -> dict[str, Any]:
        return {"output_hidden_state_idx": self.layer_idx}

    def absorb(self, hidden: mx.array, start: int) -> None:
        """Keep the rows of ``hidden`` ([1, T, D], prompt positions ``start .. start + T``) that are tap positions."""
        end = start + int(hidden.shape[1])
        for p in self.positions:
            if start <= p < end:
                self._rows[p] = hidden[0, p - start]

    def complete(self) -> bool:
        return len(self._rows) == len(self.positions)

    def rows(self) -> mx.array:
        """[len(positions), D] in position order; raises when a span was skipped (a prefix-cache hit)."""
        if not self.complete():
            missing = [p for p in self.positions if p not in self._rows]
            raise RuntimeError(
                f"speech tap incomplete: {len(missing)} of {len(self.positions)} positions never ran"
            )
        if not self.positions:
            return mx.zeros((0, 0))
        return mx.stack([self._rows[p] for p in self.positions])
