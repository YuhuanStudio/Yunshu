# Upstream (derived): ashhart/TensorFold (MIT) src/tensorfold/engine/allocate.py @ 34bae79a
"""Cost-aware draft allocation across rows (TensorFold's rule, MIT).

Adapted from TensorFold ``engine/allocate.py`` (https://github.com/ashhart/
TensorFold, MIT; see THIRD_PARTY_NOTICES.md). Every row's pending token always
runs; each extra draft row is granted greedily to the row whose next draft is
most likely to land (``chain`` probabilities: the ``j``-th draft lands only if
every earlier one did), and the round keeps the allocation that maximizes
expected committed tokens per unit of step cost. With a flat cost curve
(bandwidth-bound: more rows cost ~nothing) rows draft deep; once wider forwards
cost more than they land, drafting stops by itself — no row-count thresholds.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence


def allocate(
    fixed_rows: int,
    probs: Sequence[Sequence[float]],
    cost_ms,
    max_rows: int,
    chain_ms: float = 0.0,
    prev: Sequence[int] | None = None,
    hysteresis: float = 0.05,
) -> list[int]:
    """Drafts per row. ``fixed_rows``: rows that run anyway (one pending
    token per decoding row); ``probs[s]``: row ``s``'s chance that its 1st,
    2nd, .. draft lands (at most its window); ``cost_ms(rows)``: step cost at
    ``rows`` packed rows; ``chain_ms``: drafting cost per chain depth (the
    deepest row sets how many sequential head steps the drafts take). A step's
    packed width is ``fixed_rows + sum of the drafts`` — every window position
    is one packed row (the fused verify packs Σ widths; the cost curve observes
    ``sum(lens)``) — so each grant prices at +1 and ``max_rows`` bounds that
    sum. The retired ``padded`` mode priced ``fixed_rows * (1 + deepest)``: no
    kernel path right-pads to the deepest window, and on mixed-depth batches it
    overpriced the window, pricing out exactly the shapes where a row that
    cannot pay for one must not force plain decode on the others (SPEC-27).

    ``prev``: the round's previous pick for the same rows. The greedy re-rates
    every step and the rates drift (acceptance EMAs move, curve points move), so
    without a margin the argmax flips between near-equal allocations step after
    step — the served b_c4L under per-row verify rotated ``[1,0,0,1,1]``/
    ``[0,0,1,1,1]``/``[1,1,1,0,0]`` (window 83's rerun, depth_hist), drafted
    1208 tokens against the uniform arm's 1428 and lost 2.3 s of wall on a
    13.8 s cell. The previous pick is kept unless another allocation rates
    better by more than ``hysteresis`` — the same rule and margin ``window_depth``
    applies to a lone row's depth (SPEC-27 lead review 12-15: "use
    hysteresis/minimum dwell so depth does not oscillate per row per step").
    A pick is clamped into each row's current window, so rows whose room shrank
    keep what they still admit."""
    counts = [0] * len(probs)
    rows = int(fixed_rows)
    expected = float(sum(1 for _ in probs))  # every row commits >= 1 token
    deepest = 0

    def rate(total: int) -> float:
        spent = float(cost_ms(total)) + chain_ms * deepest
        return expected / max(spent, 1e-6)

    best, best_counts = rate(rows), list(counts)
    heap = [(-p[0], s) for s, p in enumerate(probs) if p]
    heapq.heapify(heap)
    while heap and rows < max_rows:
        neg, s = heapq.heappop(heap)
        counts[s] += 1
        deepest = max(deepest, counts[s])
        rows += 1
        if rows > max_rows:
            break
        expected -= neg
        if counts[s] < len(probs[s]):
            heapq.heappush(heap, (-probs[s][counts[s]], s))
        now = rate(rows)
        if now > best:
            best, best_counts = now, list(counts)
    if prev is not None and len(prev) == len(probs):
        held = [
            min(int(p), len(probs[s])) if probs[s] else 0 for s, p in enumerate(prev)
        ]
        exp_held = float(len(probs)) + sum(
            sum(probs[s][: held[s]]) for s in range(len(probs))
        )
        rate_held = exp_held / max(
            float(cost_ms(int(fixed_rows) + sum(held)))
            + chain_ms * max(held, default=0),
            1e-6,
        )
        if rate_held * (1.0 + hysteresis) >= best:
            return held
    return best_counts


def chain(rates: Sequence[float], count: int) -> list[float]:
    """Chance the ``j``-th draft lands given per-depth acceptance ``rates``."""
    out, reach = [], 1.0
    for j in range(count):
        reach *= rates[j] if j < len(rates) else rates[-1]
        out.append(reach)
    return out


trusted_samples = 4  # samples of a width before the allocator stops probing it
SLOPE_PRIOR = 0.03  # extra cost per row, as a fraction of a lone measured step


class CostCurve:
    """Step cost by packed rows: measured points, linear between them, the
    per-row slope of the last two points beyond the widest one (with a single
    point, ``SLOPE_PRIOR`` of it per row)."""

    def __init__(self, points: dict[int, float] | None = None):
        self.points: dict[int, float] = dict(points or {})
        self.counts: dict[int, int] = {}
        self.ticks = 0
        self.last: dict[int, int] = {}  # tick of each width's latest sample
        self.spikes: dict[int, int] = {}  # consecutive extreme-rise samples per width

    def probe_width(self, widths: Sequence[int]) -> int | None:
        """The least-measured of ``widths`` when it has fewer than ``trusted_samples`` samples, else None. A width the
        allocator never picks keeps its first (compile-inflated) sample forever, so it is priced out for good; the
        caller runs it for one round now and then, which replaces the guess with a measurement."""
        least = min(widths, key=lambda w: (self.counts.get(w, 0), w), default=None)
        if least is None or self.counts.get(least, 0) >= trusted_samples:
            return None
        return least

    def stale_width(self, widths: Sequence[int], current: int) -> int | None:
        """The width other than ``current`` whose latest sample is oldest. A trusted width can still hold a wrong
        price (samples taken while another request's prefill shared the GPU); once priced out it is never run
        again, so nothing corrects it. The caller runs it for one round now and then."""
        others = [w for w in widths if w != current]
        if not others:
            return None
        return min(others, key=lambda w: (self.last.get(w, -1), w))

    def stale_key(self, current: int) -> int | None:
        """The held key other than ``current`` whose latest sample is oldest — the multi-row curve's analogue of
        ``stale_width``. The shared curve (rows >= 2) is keyed by packed totals (the sum of the rows' window
        lengths), not per-row widths, and it never had a re-probe: a total priced while another
        request's prefill shared the GPU keeps the allocator away from that depth forever, and nothing corrects
        it. None when the curve holds no other key (the vocabulary is the curve's own points, so an unmeasured
        key is not stale — that is ``probe_width``'s lone-row job)."""
        others = [k for k in self.points if k != current]
        if not others:
            return None
        return min(others, key=lambda k: (self.last.get(k, -1), k))

    def usable_stale_keys(self, fixed: int, max_depth: int, current: int) -> list[int]:
        """The held keys a multi-row re-probe can actually run, oldest sample first: ``k`` skips
        ``current`` (the step's own coordinate), is packable by a uniform round at ``fixed`` rows
        (``k % fixed == 0``) and needs a depth in ``1..max_depth`` (``k // fixed - 1``). A key the
        re-probe cannot execute wastes the round: window 53's b_c2L basin held keys below
        ``fixed`` (ramp-up totals) and one at depth 0 (a plain round) older than the poisoned key,
        and ``stale_key`` returned those — while the poisoned key waited 156 rounds."""
        cands = [
            k
            for k in self.points
            if k != current and k % fixed == 0 and 1 <= k // fixed - 1 <= max_depth
        ]
        cands.sort(key=lambda k: (self.last.get(k, -1), k))
        return cands

    def observe(self, rows: int, ms: float, weight: float = 0.2) -> None:
        self.ticks += 1
        self.last[rows] = self.ticks
        self.counts[rows] = self.counts.get(rows, 0) + 1
        old = self.points.get(rows)
        if old is None:
            # a first sample at a new width often carries one-time costs
            # (kernel compiles): bound it by what the curve predicts
            ms = min(ms, 2.0 * self(rows)) if self.points else ms
            self.points[rows] = ms
        else:
            extreme = ms > 2.0 * old
            if extreme:
                streak = self.spikes[rows] = self.spikes.get(rows, 0) + 1
            else:
                streak = self.spikes[rows] = 0
            if extreme and streak < 2:
                # An extreme rise is a one-time event until it repeats: a row joining mid-batch, a
                # prefill sharing the GPU, a periodic flush. SPEC-27 L3 rejected these only while
                # the key was thinly sampled (window 46's b_c2L: one 146 ms sample rose key 6 from
                # 25 to 47 and locked [1,0,0] for 387 of 400 calls) — but window 53's corrected A/B
                # poisoned the SAME cell through the trusted side: key 6 had 8+ samples, one ~155 ms
                # bill (an overlapping long prefill, past the two-step `_cost_skip` gate) was
                # absorbed at full weight (25.3 -> 51.2), and the shallow picks that followed never
                # sampled key 6 again for 156 rounds — 43% of the cell at -13.4% aggregate. The
                # distrust now applies to every key: the FIRST consecutive extreme sample moves the
                # price not at all (it still counts and ages the key, so the staleness re-probe can
                # find it), and a genuinely sustained regime change — the second consecutive extreme
                # sample — is absorbed. A normal sample between two extremes resets the streak.
                ms = old
            # fall fast (one-time costs inflate early samples), rise slowly
            self.points[rows] = old + (0.5 if ms < old else weight) * (ms - old)
        # a narrower window runs a subset of a wider one's work: it cannot cost more. An inflated
        # narrow point would make the allocator prefer deep windows and never re-measure the narrow one
        here = self.points[rows]
        for x in [x for x in self.points if x < rows and self.points[x] > here]:
            self.points[x] = here

    def __call__(self, rows: int) -> float:
        if not self.points:
            return float(rows)  # unknown: every row costs the same
        xs = sorted(self.points)
        if rows in self.points:
            return self.points[rows]
        below = [x for x in xs if x < rows]
        above = [x for x in xs if x > rows]
        if below and above:
            a, b = below[-1], above[0]
            fa, fb = self.points[a], self.points[b]
            return fa + (fb - fa) * (rows - a) / (b - a)
        if above:
            return self.points[above[0]]
        if len(xs) >= 2:
            a, b = xs[-2], xs[-1]
            slope = max((self.points[b] - self.points[a]) / (b - a), 0.0)
        else:
            # one point: rows beyond it cost a few percent each (decode is
            # bandwidth-bound; wider windows get measured, then interpolated)
            slope = self.points[xs[-1]] * SLOPE_PRIOR
        return self.points[xs[-1]] + slope * (rows - xs[-1])


__all__ = ["CostCurve", "WindowCost", "allocate", "chain", "window_depth"]


def fair_nodes(rooms: Sequence[int], budget: int = 32, turn: int = 0) -> list[int]:
    """Draft nodes per decoding row after reserving every row's root.

    Each live row receives one node before any receives its next; capped or
    non-drafting rows return their unused share. Rotate the first recipient
    each round so a remainder does not always favor an older request.
    """
    if budget < len(rooms) or any(room < 0 for room in rooms):
        raise ValueError(
            "node budget must cover every root and rooms must be nonnegative"
        )
    counts = [0] * len(rooms)
    if not rooms:
        return counts
    order = [(turn + b) % len(rooms) for b in range(len(rooms))]
    left = budget - len(rooms)
    while left:
        live = [b for b in order if counts[b] < rooms[b]]
        if not live:
            break
        for b in live:
            counts[b] += 1
            left -= 1
            if not left:
                break
    return counts


def dflash_room(position: int, remaining: int, copied: int) -> int:
    """Model-tree allowance at the current KV position, or the copy's own allowance.

    At 128K the baseline already settles on seven model nodes. Avoid its wide
    warmup/reprobes there; a copy chain still uses its separate confidence cap.
    The root is reserved separately by fair_nodes.
    """
    if copied:
        return copied
    return min(7 if position >= 131072 else 15, max(0, remaining))


class WindowCost:
    """One row's measured milliseconds of a decode step by window length ``T`` (pending token + drafts).

    Nothing is assumed about the slope: a MoE target pays about 0.4 of a one-token step for every extra
    position, a small dense one a few percent. Lengths between measured points interpolate, longer ones
    extrapolate the last two points' slope; a shorter window never costs more than a longer one."""

    WEIGHT = 0.3

    def __init__(self) -> None:
        self.points: dict[int, float] = {}

    def observe(self, length: int, ms: float) -> None:
        old = self.points.get(length)
        here = ms if old is None else old + self.WEIGHT * (ms - old)
        self.points[length] = here
        for x in [x for x in self.points if x < length and self.points[x] > here]:
            self.points[x] = here
        for x in [x for x in self.points if x > length and self.points[x] < here]:
            self.points[x] = here

    @property
    def explored(self) -> bool:
        """A one-token step and at least one longer window are measured: the slope is known."""
        return 1 in self.points and any(x > 1 for x in self.points)

    def __call__(self, length: int) -> float:
        xs = sorted(self.points)
        if length in self.points:
            return self.points[length]
        below = [x for x in xs if x < length]
        above = [x for x in xs if x > length]
        if below and above:
            a, b = below[-1], above[0]
            return self.points[a] + (self.points[b] - self.points[a]) * (length - a) / (
                b - a
            )
        if above:
            return self.points[above[0]]
        if len(xs) >= 2:
            a, b = xs[-2], xs[-1]
            slope = max((self.points[b] - self.points[a]) / (b - a), 0.0)
            return self.points[b] + slope * (length - b)
        return self.points[xs[-1]]


def window_depth(
    rates: Sequence[float],
    cost: WindowCost,
    room: int,
    current: int | None = None,
    hysteresis: float = 0.05,
) -> int:
    """Drafts for the next window: ``argmax_k E(k) / ms(k + 1)`` with ``E(k) = 1 + sum_{j<=k} p_j``, ``p_j``
    the chance the first ``j`` drafts all land (running product of the per-depth conditional ``rates``).
    Depth ``k`` beats plain decode exactly when ``sum_{j<=k} p_j > ms(k + 1) / ms(1) - 1``; 0 means no
    window pays. Unmeasured costs (no window yet measured): full ``room``, which measures them.
    ``current`` keeps its depth unless another one is better by more than ``hysteresis``."""
    if room <= 0:
        return 0
    if not cost.explored:
        return room
    scores, expected, reach = [1.0 / max(cost(1), 1e-9)], 1.0, 1.0
    for k in range(1, room + 1):
        reach *= rates[k - 1] if k - 1 < len(rates) else rates[-1]
        expected += reach
        scores.append(expected / max(cost(k + 1), 1e-9))
    best = max(range(room + 1), key=lambda k: (scores[k], -k))
    if (
        current is not None
        and 0 <= current <= room
        and scores[current] * (1 + hysteresis) >= scores[best]
    ):
        return current
    return best
