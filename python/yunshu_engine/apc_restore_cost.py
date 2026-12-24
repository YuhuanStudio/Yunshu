"""Device-local admission estimates for automatic media checkpoint restores.

Learn from serialized requests, without a model/device lookup table. A restore is worth it when its own cost (the
launch plus reading and writing the checkpoint) is below recomputing the prefix it saves. The suffix is prefilled
either way, and a launch is charged once. The launch is what a restored request took beyond its suffix (the caller
takes the SSD reload off); the smallest of the recent samples counts, so one slow request does not set it, and since a
refused restore measures nothing, every eighth one the launch alone would refuse is made anyway. This affects reuse
only: cold recomputation remains the correctness fallback.
"""

from dataclasses import dataclass, field


@dataclass
class MediaRestoreCost:
    token_s: float = 0.0
    revisit_s: float = 0.0
    skips: int = 0
    launches: list[float] = field(default_factory=list)
    refused: int = 0

    def observe(self, tokens: int, cached: int, seconds: float) -> None:
        if tokens <= 0 or not 0 < seconds < 60:
            return
        if cached == 0:
            self.token_s = seconds / tokens
            return
        fresh = tokens - cached
        # a quick restore can take less than its suffix alone is estimated at: that is a launch of nothing, not no sample
        launch = max(0.0, seconds if fresh <= 1 else seconds - fresh * self.token_s)
        if fresh <= 1 or self.token_s:
            self.launches = [*self.launches[-7:], launch]
            self.revisit_s = min(self.launches)

    def worth(self, checkpoint_bytes: int, prefix: int, suffix: int) -> bool:
        if suffix <= 1 or not self.token_s:
            return True
        # Read and write the checkpoint, with modest effective RAM bandwidth.
        # The observed launch covers Python/MLX launch and cache merge work;
        # charging the byte term again is a conservative admission estimate.
        copy = 2 * checkpoint_bytes / 80_000_000_000
        work = prefix * self.token_s
        if self.revisit_s + copy < work:
            return True
        if copy >= work:
            return False
        self.refused += 1
        return self.refused % 8 == 0
