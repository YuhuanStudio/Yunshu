"""Device-local admission estimates for automatic media checkpoint restores.

Learn from serialized requests, without a model/device lookup table. A restore is worth it when its own cost (the
launch, taken from a one-token revisit, plus reading and writing the checkpoint) is below recomputing the prefix it
saves. The suffix is prefilled either way, and a launch is charged once: an earlier estimate added the whole
latency of the last short uncached prompt on top of it, so a prefix shorter than that prompt was never restored.
This affects reuse only: cold recomputation remains the correctness fallback.
"""

from dataclasses import dataclass


@dataclass
class MediaRestoreCost:
    token_s: float = 0.0
    revisit_s: float = 0.0
    skips: int = 0

    def observe(self, tokens: int, cached: int, seconds: float) -> None:
        if tokens <= 0 or not 0 < seconds < 60:
            return
        if cached == 0:
            self.token_s = seconds / tokens
        elif tokens - cached == 1:
            self.revisit_s = seconds

    def worth(self, checkpoint_bytes: int, prefix: int, suffix: int) -> bool:
        if suffix <= 1 or not self.token_s:
            return True
        # Read and write the checkpoint, with modest effective RAM bandwidth.
        # The observed revisit covers Python/MLX launch and cache merge work;
        # charging the byte term again is a conservative admission estimate.
        restore = self.revisit_s + 2 * checkpoint_bytes / 80_000_000_000
        return restore < prefix * self.token_s
