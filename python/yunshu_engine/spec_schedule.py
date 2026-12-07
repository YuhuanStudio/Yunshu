# Upstream (inspired): Blaizzy/mlx-vlm (MIT) mlx_vlm/speculative/dflash.py @ c8da6659
"""Cost-aware draft budget (chain depth or tree nodes).

A round verifies the first ``n`` drafts of a chain, or the first ``n`` nodes of a
tree ordered best first (every prefix is a valid tree). Draft ``i`` lands
with probability ``p[i]`` (it is on the accepted path), so the round commits
``1 + sum(p[:n])`` tokens in expectation, and the budget that maximizes
expected tokens per millisecond is

    argmax_n (1 + sum(p[:n])) / cycle_ms(n)

Both tables are learned online: ``p`` from which nodes the walk kept, and
``cycle_ms`` from the measured wall time of rounds (drafting included for
``n > 0``, none for ``n = 0``, a plain step). Verify cost grows with rows and
with context (Qwen3.8-27B at 131K: an 8-row window costs more than it lands),
so the budget shrinks by itself where wide windows do not pay. Costs of budgets
not run lately are interpolated; a neighbouring budget is tried now and then so
the table follows the context length.
"""

from __future__ import annotations

EMA = 0.03  # floor on the weight of the newest round in the node-landing estimates
PRIOR_WEIGHT = (
    8.0  # pseudo-rounds the prior counts for; a rank's weight is 1 / (rounds + this)
)
SAMPLES = 8  # cycle-time samples kept per budget
PROBE = 6  # rounds spent alternating the full and half budget to read the row cost
REPROBE_EVERY = 64  # rounds between probes once settled
REPROBE_EVERY_AWARE = 256  # the context-aware table re-probes less often: a probe round leaves the pipelined plain step
WARMUP = 3  # rounds at the full budget before any probing
MIN_GAIN = 1.03  # a smaller budget must beat the full one by this factor


class NodeBudget:
    def __init__(
        self,
        size: int,
        prior=None,
        plain_ms: float = 43.0,
        row_ms: float = 0.5,
        draft_ms: float = 10.0,
        widths: tuple[int, ...] | None = None,
        floor: int = 0,
    ):
        self.size = int(size)
        # narrowest budget the choice and its probes may use (1: a caller that decides plain-vs-draft elsewhere never gets a plain step here)
        self.floor = max(0, min(int(floor), self.size))
        # budgets the choice may land on (None: any): a verify's cost steps with its rows
        # (the fast tree: 8-token attention groups, 16-row projection blocks), so a
        # budget between two steps pays the upper one's cost for fewer nodes
        self.widths = (
            None
            if widths is None
            else tuple(sorted({0, *(int(w) for w in widths if 0 < w <= self.size)}))
        )
        prior = list(prior or [])
        # per-node landing probability: the prior, decaying for unlisted nodes
        self.p = [float(prior[i]) if i < len(prior) else 0.05 for i in range(self.size)]
        self.seen = [0] * self.size
        self.samples: dict[int, list[float]] = {}
        self._prior_cost = (plain_ms, row_ms, draft_ms)
        self.rounds = 0
        self.last = self.size
        self._half = max(1, self.size // 2)
        self.bucket: int | None = (
            None  # context-length bucket the cost samples belong to (None: not context aware)
        )
        self._best_n = 0
        self._epoch = 0  # rounds already spent before the current bucket's probe began

    # -- cost model ------------------------------------------------------------------
    @staticmethod
    def _median(values):
        ordered = sorted(values)
        return ordered[len(ordered) // 2]

    def _fit(self):
        """(anchor budget, its median cycle ms, ms per row) from what was measured."""
        known = sorted(n for n, v in self.samples.items() if n > 0 and len(v) >= 2)
        plain, row, draft = self._prior_cost
        if not known:
            return None
        lo, hi = known[0], known[-1]
        med_lo = self._median(self.samples[lo])
        if hi - lo >= 2:
            slope = (self._median(self.samples[hi]) - med_lo) / (hi - lo)
            return lo, med_lo, max(slope, 0.2)
        return lo, med_lo, row

    def cycle_ms(self, n: int) -> float:
        plain, row, draft = self._prior_cost
        fit = self._fit()
        if n == 0 and self.samples.get(0):
            return self._median(self.samples[0])
        if fit is None:
            return plain + (draft + row * n if n else 0.0)
        lo, med, slope = fit
        if n == 0:
            return max(1.0, med - draft - slope * lo)
        return med + slope * (n - lo)

    def smoothed(self) -> list[float]:
        """Landing probabilities made non-increasing in rank (pool adjacent violators).

        Nodes are ordered best first, so rank ``i`` cannot land more often than rank
        ``i - 1``. The raw per-rank EMAs are noisy and read 0.0 after a few misses on the
        rarely verified tail; pooling keeps the tail's real total, which is what decides
        whether a wider round pays when the row cost is nearly flat."""
        blocks: list[list[float]] = []  # [mean, count]
        for value in self.p:
            blocks.append([value, 1.0])
            while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
                v2, w2 = blocks.pop()
                v1, w1 = blocks.pop()
                blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
        out: list[float] = []
        for mean, count in blocks:
            out.extend([mean] * int(count))
        return out

    def expected_tokens(self, n: int) -> float:
        return 1.0 + sum(self.smoothed()[:n])

    def best(self) -> int:
        """The budget with the most expected tokens per ms, or the full one unless
        another is clearly better: measured cycle times are noisy."""

        def rate(n):
            return self.expected_tokens(n) / self.cycle_ms(n)

        top = max(
            self.widths
            if self.widths is not None
            else range(self.floor, self.size + 1),
            key=rate,
        )
        return top if rate(top) > MIN_GAIN * rate(self.size) else self.size

    # -- per round -------------------------------------------------------------------
    @staticmethod
    def context_bucket(ctx: int) -> int:
        """Doubling buckets from 1K tokens: the verify's attention cost per drafted node grows with the KV length."""
        return max(0, int(ctx) >> 10).bit_length()

    def choose(self, room: int, ctx: int | None = None) -> int:
        """Nodes to verify this round (``room``: most tokens the request can still use).

        ``ctx``, the row's context length, makes the cost table context aware: the measured cycle times belong to the
        length they were taken at, so when the length moves to another bucket they are dropped and the probe runs again
        (the full budget, the half budget and a plain step), and the plain step is part of every probe so the choice
        is made against the plain cost at THIS length. Landing probabilities carry over."""
        cap = min(self.size, max(0, room))
        aware = ctx is not None
        if aware and ctx is not None:
            bucket = self.context_bucket(ctx)
            if self.bucket is not None and bucket != self.bucket:
                self.samples = {}
                self._epoch = (
                    self.rounds
                )  # probe at once at a length the table was not measured at
            self.bucket = bucket
        r = (
            self.rounds - self._epoch - (0 if aware else WARMUP)
        )  # a context-aware table probes from its first round
        every = REPROBE_EVERY_AWARE if aware else REPROBE_EVERY
        reprobe = r >= every and (r % every) < PROBE
        if r < 0:
            n = cap
        elif r < PROBE or reprobe:
            if aware:
                # cheap probe: a wide one only as far as the choice is currently using (cost slope needs two widths >= 2 apart)
                hi = min(cap, max(4, self._best_n + 2))
                n = (hi, min(2, hi), self.floor)[r % 3]
            else:
                n = cap if r % 2 == 0 else min(self._half, cap)  # read the row cost
        else:
            self._best_n = self.best()
            n = min(self._best_n, cap)
        self.last = n
        return n

    def summary(self) -> str:
        """One line for a log: the cycle samples (count x median ms) per width, the smoothed landing probabilities and the choice."""
        cost = " ".join(
            f"{n}:{len(v)}x{self._median(v):.1f}"
            for n, v in sorted(self.samples.items())
        )
        land = ",".join(f"{x:.2f}" for x in self.smoothed()[:7])
        return f"cost ms [{cost}] landing [{land}] best {self._best_n} bucket {self.bucket} rounds {self.rounds}"

    def observe(
        self,
        n: int,
        landed_nodes,
        cycle_ms: float,
        *,
        first: bool = False,
        cost_key: int | None = None,
    ) -> None:
        """``landed_nodes``: indices (in topology order) of the drafted nodes on the accepted path.

        ``cost_key``: the width the cycle time is filed under when it is not this row's own. In a batch the round's time is
        the pack's (every row's window), so a row that drafted ``n`` while the others drafted more was not a width-``n``
        round; the lane files it under the pack's mean width, which is also what a row choosing its width assumes of the
        others."""
        self.rounds += 1
        landed = set(landed_nodes)
        for i in range(min(n, self.size)):
            weight = max(EMA, 1.0 / (self.seen[i] + PRIOR_WEIGHT))
            self.seen[i] += 1
            self.p[i] += weight * ((1.0 if i in landed else 0.0) - self.p[i])
        if first:
            return  # the first round carries the prefill-to-decode switch
        bucket = self.samples.setdefault(n if cost_key is None else cost_key, [])
        bucket.append(cycle_ms)
        del bucket[:-SAMPLES]


class ModePriors:
    """Per-mode (greedy / sampled) landing prior carried across rows.

    A sampled row lands fewer drafted nodes than a greedy one, so the two modes keep separate
    priors: a new row starts from what finished rows of ITS mode learned (blended with the
    static prior), and a row's observations never touch the other mode's state. The budget
    only sizes the verify tree, so the emitted tokens do not depend on it."""

    BLEND = 0.5  # weight of a finished row's learned landing in its mode's prior

    def __init__(self) -> None:
        self._p: dict[bool, list[float]] = {}

    def prior(self, sampled: bool, static) -> list[float]:
        return list(self._p.get(bool(sampled), static))

    def learn(self, sampled: bool, budget: NodeBudget) -> None:
        if budget.rounds < WARMUP + PROBE:
            return  # too little history to say anything about the mode
        cur = self._p.get(bool(sampled), list(budget.p))
        self._p[bool(sampled)] = [
            (1 - self.BLEND) * c + self.BLEND * v
            for c, v in zip(cur, budget.smoothed(), strict=False)
        ]


__all__ = ["ModePriors", "NodeBudget"]


# -- chain depth ---------------------------------------------------------------------

# landing probability of the i-th draft of a chain before the round history says otherwise
CHAIN_PRIOR = [0.74, 0.49, 0.29, 0.19, 0.12, 0.09, 0.08]
