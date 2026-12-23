"""Stop a reply that has begun to repeat itself (B-139, ``YUNSHU_REPEAT_STOP_TOKENS``, off by default).

A model caught in a loop repeats one block of tokens until ``max_tokens``, which for an agent is minutes of GPU.
A loop here is a block of at most ``MAX_PERIOD`` tokens repeated without a break (at least three times) for the set
number of tokens; the reply then ends as if it had reached its length limit.
"""

from __future__ import annotations

from collections.abc import Sequence

# A block longer than this is not looked for: its repeats are paragraphs, which real text does contain.
MAX_PERIOD = 64


class RepeatWatch:
    """One reply's run length per block size; ``add`` costs ``MAX_PERIOD`` comparisons a token."""

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        self._run = [0] * (MAX_PERIOD + 1)

    def add(self, context: Sequence[int]) -> bool:
        """Feed the newest token of ``context`` (prompt and reply so far); True once a loop is ``limit`` long."""
        token, run = context[-1], self._run
        looping = False
        for period in range(1, min(MAX_PERIOD, len(context) - 1) + 1):
            if context[-1 - period] == token:
                run[period] += 1
                # the stretch is long enough and holds the block at least three times
                looping = looping or (
                    run[period] + period >= self.limit and run[period] >= 2 * period
                )
            else:
                run[period] = 0
        return looping
