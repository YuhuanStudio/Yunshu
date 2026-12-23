"""Model-free drafter of the round driver: n-gram prompt lookup on the generic layer.

The proposer (``CopyProposer``, the ``CopyDrafter`` lookup) runs on the host after each emit: the row's context (prompt +
emitted tokens, ending with the pending token) proposes the tokens that followed its longest earlier
match, the driver feeds ``[pending, *drafts]`` as one window and keeps the prefix whose top-1 equals
the draft (``RoundDriver._decode_step``, the same verification as every other window).

Guarantee: on the generic layer a window is one upstream T>1 forward whose positions take the one-token
arithmetic (``kernels.window_rows`` / ``hc_rows`` / ``window_ssm``), so every kept token and logprob equals plain
decode, solo and beside other rows (result files: the gspec-spec-* ab runs; T1:
scripts/research/generic_spec_window_probe.py). Speculation stays an opt-in (per-request ``spec_decode`` or
``YUNSHU_NGRAM_DEFAULT``), greedy and keyed-sampler rows, and its replies are cached under their own APC namespace. Packed Qwen3.5 / Flash-Next rows never take this drafter: their windows are
batch-invariant tree verifies (DFlash copy drafts, MTP) and stay on that path.
"""

from __future__ import annotations

from typing import Any

from .allocate import WindowCost, window_depth

# a ``taps`` entry: the target's last-layer output after its final norm (not a layer index)
LAST_HIDDEN = -1
MAX_DRAFT = 5  # drafts per window (the text engine's k)
MAX_COOL = 8
WARM_STEPS = 3  # plain steps first: they measure what one token costs on this row
SLOW_COOL = (
    24  # steps a row decodes plain after no window depth paid, before one depth-1 probe
)
RATE_PRIOR = 0.6  # per-depth hit rate before any window was observed
EMA = 0.3


class CopyProposer:
    """The model-free proposer: ``CopyDrafter``'s longest-backward-match lookup over the row's whole context (prompt plus
    emitted tokens), behind ``propose(context)``. One implementation for every row that drafts from its own text: the
    prompt-copy rounds of head and DFlash rows use the same drafter. A match shorter than ``MIN_MATCH`` proposes nothing."""

    NGRAM = 2  # tokens hashed into the index key
    MIN_MATCH = 2  # backward-matching tokens needed to propose

    def __init__(self) -> None:
        self._build()

    def _build(self) -> None:
        from ..copy_drafter import CopyConfig, CopyDrafter

        self.drafter = CopyDrafter(
            CopyConfig(ngram=self.NGRAM, min_match=self.MIN_MATCH), max_draft=MAX_DRAFT
        )

    def propose(self, context: list[int]) -> list[int]:
        seen = self.drafter.ctx
        n = len(seen)
        # The index is append-only: a context shorter than what it indexed, or whose last indexed tokens changed (a
        # rolled-back pending tail), rebuilds the index from the context instead of proposing from stale text.
        if n and (
            n > len(context) or context[max(0, n - 8) : n] != seen[max(0, n - 8) : n]
        ):
            self._build()
        self.drafter.extend(context[len(self.drafter.ctx) :])
        draft = self.drafter.lookup(MAX_DRAFT)
        return draft if self.drafter.last_match >= self.MIN_MATCH else []


def make_proposer(kind: str = "ngram") -> CopyProposer:
    """A fresh per-row proposer (the row's own index over its context)."""
    return CopyProposer()


class NgramDrafter:
    """One row's proposer plus its back-off. A window with no accepted draft costs a wider verify for
    one token, so a row that keeps missing proposes less often (resets on any hit). Windows also cost
    more than a plain step (more expert weights, a T>1 attention over a long cache): the row measures what
    a step costs at each window length and how often each depth lands, and drafts the depth that maximizes
    expected tokens per millisecond (``allocate.window_depth``; none when no depth beats a plain step)."""

    name = "n-gram"  # log label of the row
    mode = "ngram"  # spec_mode of the row
    # True: the driver hands this drafter the target's hidden state (``carry``)
    needs_hidden = False
    needs_target_cache = False
    # True: drafts only while its row decodes alone (reads the whole batch's state)
    lone_only = False
    taps: tuple[
        int, ...
        # target layers whose hiddens the drafter reads (``absorb`` of kept positions); ``(LAST_HIDDEN,)``: the final normed hidden
    ] = ()
    window = 128  # prompt positions of context a block drafter keeps (its ring size)

    def absorb(self, hidden: Any) -> None:
        """Committed positions' tap hiddens ``[n, D]`` (prompt tail at the first call, then each step's kept
        positions); only a drafter with ``taps`` receives them."""

    def __init__(self, kind: str = "ngram", *, proposer=None) -> None:
        self.kind = kind
        self.k = MAX_DRAFT
        self.proposer = proposer if proposer is not None else make_proposer(kind)
        self.misses = 0
        self.cool = 0
        self.windows = self.drafted = self.landed = 0
        # per drafted depth d: [windows, landed drafts]; per position j (0-based): [windows that reached it, drafts that landed]
        self.depth_stats: dict[int, list[int]] = {}
        self.pos_stats: list[list[int]] = [[0, 0] for _ in range(16)]
        self.steps = 0
        self.cost = WindowCost()  # this row's measured ms of a step by window length
        self.rates = [
            RATE_PRIOR
        ] * 16  # chance a draft at depth j lands given every earlier one did
        self.depth: int | None = None  # drafts of the last window (hysteresis anchor)
        # the last verdict was "no depth pays": one depth-1 window after the cool-down
        self.probe = False

    def propose(self, context: list[int], room: int) -> list[int]:
        """Up to ``room`` draft tokens after ``context[-1]``, cut to the depth that pays; empty while cooling."""
        if room <= 0 or self.steps < WARM_STEPS:
            return []
        if self.cool > 0:
            self.cool -= 1
            return []
        if self.probe:
            self.probe = False
            depth = 1
        else:
            depth = window_depth(self.rates, self.cost, room, self.depth)
        self.depth = depth
        if depth == 0:
            # no window pays on this row now: plain steps for a while, then one depth-1 window re-measures
            self.cool, self.probe = SLOW_COOL, True
            return []
        return [int(t) for t in self._propose(context, depth)[:depth]]

    def _propose(self, context: list[int], room: int) -> list[int]:
        return list(self.proposer.propose(context))

    def observe_step(self, length: int, seconds: float) -> None:
        """One decode step of this row (a window of ``length`` positions) cost ``seconds``."""
        self.steps += 1
        if self.steps > 1:  # the first step after a prompt carries one-off costs
            ms = seconds * 1e3
            if length not in self.cost.points and self.cost.points:
                ms = min(
                    ms, 2.0 * self.cost(length)
                )  # a new length's first sample carries kernel compiles
            self.cost.observe(length, ms)

    def depth_report(self) -> str:
        """Windows per drafted depth and the acceptance of each draft position (a draft is tried only when every
        earlier one landed): ``depths 2:31 3:8 pos 0.91 0.74``."""
        depths = " ".join(f"{k}:{v[0]}" for k, v in sorted(self.depth_stats.items()))
        pos = " ".join(f"{h / t:.2f}" for t, h in self.pos_stats if t)
        return f"depths {depths or '-'} pos {pos or '-'}"

    def cost_report(self) -> str:
        """This row's measured ms of a whole decode step (proposal + verify) by window length: ``1:28.1 2:47.0``."""
        return (
            " ".join(f"{k}:{v:.1f}" for k, v in sorted(self.cost.points.items())) or "-"
        )

    def observe(self, drafted: int, landed: int) -> None:
        if not drafted:
            return
        self.windows += 1
        self.drafted += drafted
        self.landed += landed
        d = self.depth_stats.setdefault(drafted, [0, 0])
        d[0] += 1
        d[1] += landed
        for j in range(min(drafted, landed + 1, len(self.pos_stats))):
            self.pos_stats[j][0] += 1
            self.pos_stats[j][1] += 1 if j < landed else 0
        for j in range(min(drafted, landed + 1, len(self.rates))):
            self.rates[j] += EMA * ((1.0 if j < landed else 0.0) - self.rates[j])
        if landed:
            self.misses = 0
            return
        self.misses += 1
        self.cool = min((1 << self.misses) - 1, MAX_COOL)
