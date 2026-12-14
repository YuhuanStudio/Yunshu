# Upstream (inspired): jundot/omlx (Apache-2.0) omlx/speculative/dflash/depth.py @ 99817e05
"""Draft depth chosen from realized rates, per pack shape.

One table per (greedy | sampled, context bucket, rows in the pack). For every width tried (0 is the plain step) it keeps the tokens a row
committed in a round and the milliseconds from that round's start to the next round's start, both decayed, and the width with the most
committed tokens per millisecond runs. Predicted landing rates are not used: the realized ones already include what a round costs
beyond its verify (the commit, the readback, the host work between rounds), which a model of nodes and cycle time leaves out.

A first sweep tries the ceiling, plain, half of it and one. A new request (``restart``) re-reads the widths the table knew, the two
best first (the old rates only set the order, they never decide: the text is a new one). Afterwards a neighbour of the best width is
tried for a few rounds, and while the neighbour beats what it was tried against the walk goes on in that direction without waiting, so
a text that lands many drafts climbs to its depth in a few steps. Tries are spaced by the fourth power of the rate ratio between the best
width and its neighbours (a neighbour far behind is tried less often), at most MAX_SPACING times. The ceiling is a bound, not a tuning
knob: a text that lands few drafts settles on a shallow width by itself.
"""

from __future__ import annotations

DECAY = 0.85  # weight of earlier rounds (about the last seven count)
MIN_SAMPLES = 3  # rounds a width needs since the last restart before its rate competes
HOLD_LANE = 12  # rounds a tried lane width runs
WARMUP_LANE = 3  # of them the first rounds after a change to a lane width do not count (the drafter ring is cold after plain)
HOLD_PLAIN = 7  # plain steps in a row: the pipelined plain step needs a few to reach its steady period (the engine reads from the third)
HOLD_NEIGHBOUR = HOLD_LANE
HYSTERESIS = 1.04  # a width must beat the incumbent by this factor to take over
EXPLORE_EVERY = 88  # rounds on the best width between tries of a neighbour that is as good as it (a try runs HOLD_LANE rounds)
MAX_SPACING = 16  # most times EXPLORE_EVERY a far-behind neighbour waits


class DepthTable:
    def __init__(self) -> None:
        # width -> [decayed tokens, decayed ms, samples, tick of the last sample, raw tokens, raw ms, samples since the last restart]
        self.stats: dict[int, list[float]] = {}
        self.tick = 0
        self._last_width: int | None = None
        self._skip = 0
        self._after_restart = False
        self._cap = 7
        self._incumbent: int | None = None
        self._hold_width = 0
        self._hold_left = 0
        self._since = 0
        self._queue: list[int] = []
        self._climb: tuple[int, int, float] | None = (
            None  # (width tried, direction, the best's rate it was tried against)
        )

    def record(self, width: int, tokens: float, ms: float) -> None:
        """One round of ``width``: ``tokens`` committed a row, ``ms`` from its start to the next round's start."""
        if width != self._last_width:
            self._last_width = (
                width  # the round that changes the width carries the change
            )
            self._skip = (
                WARMUP_LANE - 1 if width else 0
            )  # the cold ring of a lane width
            return
        if self._skip:
            self._skip -= 1
            return
        self.tick += 1
        s = self.stats.setdefault(width, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        s[0] = DECAY * s[0] + tokens
        s[1] = DECAY * s[1] + ms
        s[2] += 1
        s[3] = self.tick
        s[4] += tokens
        s[5] += ms
        s[6] += 1

    def restart(self) -> None:
        """A new request: every width must be read again, the two best of the old table first."""
        order = sorted(self.stats, key=lambda w: -self._old_rate(w))
        for s in self.stats.values():
            s[6] = 0.0
        # the old best, two above it (a lane round's cost can make the next width above plain a dip), half the ceiling
        old = order[0] if order else 0
        self._queue = list(dict.fromkeys((old, old + 2, self._cap // 2)))
        self._incumbent = None
        self._after_restart = True
        self._hold_left = 0
        self._since = 0
        self._climb = None
        self._last_width = None

    def _old_rate(self, width: int) -> float:
        s = self.stats.get(width)
        return 0.0 if s is None or s[1] <= 0 else s[0] / s[1]

    def rate(self, width: int) -> float | None:
        """Tokens a row per millisecond, or None until the width has MIN_SAMPLES rounds since the last restart."""
        s = self.stats.get(width)
        if s is None or s[6] < MIN_SAMPLES or s[1] <= 0:
            return None
        return s[0] / s[1]

    def best(self, cap: int) -> int | None:
        rated = [(r, w) for w in range(cap + 1) if (r := self.rate(w)) is not None]
        return max(rated)[1] if rated else None

    def _pick(self, cap: int) -> int | None:
        """The best width, but the incumbent stays unless another beats it by HYSTERESIS (a tie flips with the noise)."""
        top = self.best(cap)
        inc = self._incumbent
        if top is None:
            return None
        if inc is not None and inc <= cap and (held := self.rate(inc)) is not None:
            if (self.rate(top) or 0.0) < HYSTERESIS * held:
                return inc
        self._incumbent = top
        return top

    def _start(self, width: int, rounds: int) -> int:
        self._hold_width, self._hold_left, self._since = width, rounds - 1, 0
        return width

    def _hold_rounds(self, width: int) -> int:
        return HOLD_PLAIN if width == 0 else HOLD_LANE

    def choose(self, cap: int) -> int:
        """The width of this round: 0..cap (0: the plain step). A tried width is held for several rounds so its rate is read."""
        cap = max(0, cap)
        self._cap = cap
        if self._hold_left > 0 and self._hold_width <= cap:
            self._hold_left -= 1
            return self._hold_width
        while self._queue:
            width = self._queue.pop(0)
            if width <= cap and self.rate(width) is None:
                return self._start(width, self._hold_rounds(width))
        best = self._pick(cap)
        if best is None:
            self._queue = list(dict.fromkeys((cap, 0, cap // 2, min(1, cap))))
            return self.choose(cap)
        if self._after_restart:
            # the queue has been read: the walk starts at once, upward from the best read (a text that lands many drafts is
            # short, a request does not outlive the spacing between two tries)
            self._after_restart = False
            self._climb = (best, 1, 0.0)
        # the walk goes on in the direction of a neighbour that beat the width it was tried against
        if self._climb is not None:
            width, step, against = self._climb
            self._climb = None
            got = self.rate(width)
            nxt = width + (1 if step > 0 else -1)
            if (
                got is not None
                and got > against
                and 0 <= nxt <= cap
                and self.rate(nxt) is None
            ):
                self._climb = (nxt, step, got)
                return self._start(nxt, HOLD_NEIGHBOUR)
        self._since += 1
        near = [w for w in (best - 1, best + 1, best + 2) if 0 <= w <= cap]
        if near and self._since >= self._spacing(best, near):
            # the neighbour tried longest ago (a never-read one first)
            pick = min(
                near,
                key=lambda w: (
                    self.rate(w) is not None,
                    self.stats.get(w, [0, 0, 0, 0])[3],
                ),
            )
            self._climb = (pick, pick - best, self.rate(best) or 0.0)
            return self._start(pick, HOLD_NEIGHBOUR)
        return best

    def _spacing(self, best: int, near: list[int]) -> float:
        """Rounds on the best width before a neighbour is tried: EXPLORE_EVERY times the fourth power of the best's rate over the better
        neighbour's (the last rates read), at most MAX_SPACING times."""
        top = self.rate(best) or 0.0
        other = max((self._old_rate(w) for w in near), default=0.0)
        if top <= 0 or other <= 0:
            return EXPLORE_EVERY
        return EXPLORE_EVERY * min(float(MAX_SPACING), max(1.0, (top / other) ** 4))

    def summary(self) -> str:
        parts = []
        for w, s in sorted(self.stats.items()):
            if s[2]:
                parts.append(
                    f"{w}: {int(s[2])} rounds, {s[4] / s[2]:.2f} tok/round, {s[5] / s[2]:.1f} ms/round, {s[4] / s[5] if s[5] else 0:.4f} tok/ms"
                )
        return "; ".join(parts)
