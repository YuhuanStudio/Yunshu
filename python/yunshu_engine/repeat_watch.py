"""Stop a reply that has begun to repeat itself (B-139, ``YUNSHU_REPEAT_STOP_TOKENS``, off by default).

A model caught in a loop repeats one block of tokens until ``max_tokens``, which for an agent is minutes of GPU.
A loop here is one block repeated without a break, at least three times, over the set number of tokens; the reply
then ends as if it had reached its length limit (``x_yunshu.stopped_by`` says why). Blocks of up to ``MAX_PERIOD``
tokens are compared one by one; a longer block (a paragraph, the usual loop of an agent) is found by where the last
``WINDOW`` tokens were seen before, then held to the same rule.
"""

from __future__ import annotations

from collections.abc import Sequence

MAX_PERIOD = 64
WINDOW = 32  # tokens whose earlier place names the period of a longer block
LONG_PERIOD_MAX = 4096


class RepeatWatch:
    """One reply's run lengths; ``add`` costs ``MAX_PERIOD`` comparisons and one hash a token."""

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        self._run = [0] * (MAX_PERIOD + 1)
        self._seen: dict[int, int] = {}  # hash of a WINDOW -> where it ended
        self._period = self._long_run = 0

    def _looping(self, run: int, period: int) -> bool:
        # the stretch is long enough and holds the block at least three times
        return run + period >= self.limit and run >= 2 * period

    def add(self, context: Sequence[int]) -> bool:
        """Feed the newest token of ``context`` (prompt and reply so far); True once a loop is ``limit`` long."""
        token, run, at = context[-1], self._run, len(context)
        looping = False
        for period in range(1, min(MAX_PERIOD, at - 1) + 1):
            if context[-1 - period] == token:
                run[period] += 1
                looping = looping or self._looping(run[period], period)
            else:
                run[period] = 0
        return self._long(context, at) or looping

    def _long(self, context: Sequence[int], at: int) -> bool:
        if at < WINDOW:
            return False
        key = hash(tuple(context[-WINDOW:]))
        before, self._seen[key] = self._seen.get(key), at
        period = self._period
        if period and context[-1] == context[-1 - period]:
            self._long_run += 1
        else:
            period = self._period = self._long_run = 0
            if before is not None and MAX_PERIOD < at - before <= LONG_PERIOD_MAX:
                period = self._period = at - before
                self._long_run = WINDOW
        return bool(period) and self._looping(self._long_run, period)
