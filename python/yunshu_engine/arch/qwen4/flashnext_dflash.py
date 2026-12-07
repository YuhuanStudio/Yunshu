# Upstream (inspired): Blaizzy/mlx-vlm (MIT) speculative/drafters/dflash2, models/qwen4_exp/language.py @ 92b31ad3
"""DFlash2 drafting for Flash-Next rows on the round driver.

The drafter side is the one the Qwen3.5 DFlash batch uses (``dflash.DFlashBatch``: per-row context rings
fed with the target's captured layer features, one batched drafter forward for all rows, the trained
block and sliding window), so a row's context, APC window and prompt capture are inherited. The target
side differs: Flash-Next's QSA verifier is an exact chain (a tree would need per-node sparse selection),
so a row's window is the pending token and a chain of drafts, verified through the packed Flash-Next
step (``flashnext.chain_forward``: the fused HC / expert kernels once over the pack, QSA / GDN /
PLE per row on the row's own caches) and committed through upstream's speculative cache transactions.
A drafted chain takes the drafter's best candidate at each depth; the target accepts the longest prefix
equal to its own tokens, so drafts only decide how much a step commits.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import mlx.core as mx

from yunshu_engine import keyed_sampling
from yunshu_engine.arch.qwen4 import flashnext
from yunshu_engine.arch.qwen35 import dflash_ring, dflash_tree
from yunshu_engine.arch.qwen35.dflash import DFlashBatch, _plain_guided
from yunshu_engine.blocks.copy_draft import CopyRows, setting_depth
from yunshu_engine.blocks.speculative import Proposal, accept, window_spans
from yunshu_engine.constrained_spec import masks_every_row
from yunshu_engine.round_driver.allocate import fair_nodes
from yunshu_engine.round_driver.spec_round import (
    count_round,
    emit_path,
    observe_round,
)
from yunshu_engine.spec_schedule import CHAIN_PRIOR, NodeBudget

if TYPE_CHECKING:
    from yunshu_engine.round_driver.contracts import Event

logger = logging.getLogger(__name__)

# most drafter positions per round (the drafter's trained block minus one is used)
PROPOSALS = 15
# deepest chain a cost-aware budget may pick (the old lane's ``install_chain_budget``)
PLAIN_BURST = 5  # plain steps in a row that measure the plain step's steady period (the first has no queue behind it)
LANE_BURST = 8  # lane rounds in a row that measure the lane's period between rounds
EXPLORE_EVERY = 64  # steps in the faster mode between bursts of the other
SWITCH_MARGIN = 1.03  # the other mode must be this much faster to become the incumbent
LANE_DECAY = 0.85  # weight of the lane's earlier rounds in its rate (about the last seven rounds count)
LANE_SAMPLES = 3  # lane periods read before the lane's rate counts
FIRST_ROUNDS = (
    8  # tokens a row has generated before its lane rounds count toward the lane's rate
)
HEAD_FEED = 64  # positions one head catch-up forward takes
RING_CHUNK = 64  # rows one ring append takes beside a full window (Ring cap - keep)
CHAIN_DEPTH = flashnext.COPY_DEPTH


def selector_chain(draft, dh: mx.array, anchor: mx.array) -> mx.array:
    """A greedy row's draft chain through DFlash2's trained candidate selector, as the drafter's own ``select`` walks it.

    The head's top-k candidates at each position are scored by their unary logit plus a pairwise edge to the token chosen
    before them (the anchor for the first), ``sum(predecessor_codebook[prev] * hidden_projection(h) * successor_codebook[cand])``;
    the best-scoring candidate is the position's proposal. Reading the argmax of the head alone skips the edge term the drafter
    was trained with and lands far fewer drafts (Qwen4-35B-A3B prose: 1.03 tokens per round). Drafts only decide how much a
    round commits, so the output is unchanged. ``dh`` [1, P, H] and ``anchor`` [1]; no host read, the chain stays lazy."""
    sel = draft.candidate_selector
    vocab = getattr(draft, "_draft_vocab", None)
    subset = (
        vocab.logits_subset(dh)
        if vocab is not None and draft.config.final_logit_softcapping is None
        else None
    )
    if subset is not None:
        logits, ids = subset
        part = dflash_tree.top_k_ids(logits, sel.top_k)
        cands = mx.take(ids, part)
        unary = mx.take_along_axis(logits, part, axis=-1)
    else:
        logits = draft._logits(dh)[0]
        cands = dflash_tree.top_k_ids(logits, sel.top_k)
        unary = mx.take_along_axis(logits, cands, axis=-1)
    unary = unary.astype(mx.float32)
    hproj = sel.hidden_projection(dh)[0].astype(mx.float32)
    prev = anchor.reshape(-1)
    path = []
    for pos in range(int(cands.shape[0])):
        edges = mx.sum(
            sel.predecessor_codebook(prev).astype(mx.float32)
            * hproj[pos][None]
            * sel.successor_codebook(cands[pos]).astype(mx.float32),
            axis=-1,
        )
        picked = mx.argmax(unary[pos] + edges)
        prev = mx.take(cands[pos], picked).reshape(1)
        path.append(prev)
    return mx.concatenate(path).astype(mx.int32)


def walk_on_device(window: mx.array, target: mx.array):
    """The accepted chain prefix of a window on the device: ``(used, bonus)`` where ``used`` positions are
    kept (the pending token plus the drafts equal to the target's own tokens) and ``bonus`` is the
    target's token after the last kept one. ``window`` [W] and ``target`` [W] int32."""
    width = int(window.shape[0])
    if width == 1:
        return mx.array([1], dtype=mx.int32), target[:1]
    match = (window[1:] == target[:-1]).astype(mx.int32)
    accepted = mx.cumprod(match).sum()
    return (accepted + 1).astype(mx.int32).reshape(1), mx.take(
        target, accepted
    ).reshape(1)


class FlashNextDFlash(DFlashBatch):
    """The decoding rows of a Flash-Next target with a DFlash2 drafter."""

    # declared here so the methods above ``__init__`` see the types
    head: Any
    plain_steps: int
    _plain_stamp: float | None
    _rate_plain: float | None
    _lane_samples: int
    _other_tokens: float
    _other_ms: float
    _plain_made: int
    _plain_run: int
    _lane_prev: tuple[float, int] | None

    # ── plain steps the driver runs for the lane's rows ──────────────────
    def forward(self, lens: list[int], tokens: mx.array) -> mx.array:
        """The driver's plain step (one token per row): every row's window through the packed Flash-Next verify, with the
        drafter's tap features captured so the ring can catch up. ``commit_window`` keeps the window and stashes its features."""
        lens = [int(n) for n in lens]
        if len(lens) != len(self.rows) or max(lens) > flashnext.PACK_ROWS:
            raise ValueError("Flash-Next decode window is at most PACK_ROWS positions")
        self.prebuilt.clear()  # a chain queued by the last lane round was drafted from a ring this step moves on
        starts = [s for s, _ in window_spans(lens)]
        results: list = [None] * len(lens)
        try:
            for pack in flashnext.FlashNextBatch.packs(cast(Any, self), lens):
                out = flashnext.chain_forward(
                    self.lm,
                    [tokens[starts[b] : starts[b] + lens[b]][None] for b in pack],
                    [self.rows[b].cache for b in pack],
                    [flashnext.media_of(self.rows[b]) for b in pack],
                    self.capture_ids,
                )
                for b, got in zip(pack, out, strict=True):
                    results[b] = got
        except BaseException:
            for got in results:
                if got is not None:
                    got[2].abort()
            raise
        for row, got in zip(self.rows, results, strict=True):
            self.hold(row, got, "plain")
        parts = [got[0][0] for got in results]
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)

    def drop_open(self) -> None:
        """Roll back the plain forward the driver queued and never committed."""
        for row in self.rows:
            held = self._held.get(id(row))
            if held is not None and held[1] == "plain":
                self._held.pop(id(row))
                held[0][2].abort()

    def wants_plain(self, driver) -> bool:
        """Whether this step is the plain step, which the driver runs on its own pipelined path (the next step queued before this one is read
        back), instead of a lane round (drafts, a verify of several rows, a readback). The choice between the two is MEASURED, not modelled:
        each mode's throughput is read off the steps it ran (tokens per ms a row, the plain step's steady pipelined period and the period
        between two lane rounds), the faster one is the incumbent, and every ``EXPLORE_EVERY`` steps the other runs a short burst so its rate is
        measured again (an acceptance that changes with the text shows up there). A forced window or a copy run is always the lane's."""
        now = time.perf_counter()
        hard = False
        eligible = False
        for r in self.rows:
            if not r.drafting or r.force or _plain_guided(r):
                continue
            if driver._forced_window(r, flashnext.PACK_ROWS):
                hard = True
                continue
            if not max(0, r.req.max_tokens - r.generated - 1):
                continue
            if self.copy_rows is not None and self.copy_rows.propose(r):
                hard = True
                continue
            if self.head is not None and r.hslot is None:
                hard = True  # no head cache: an MTP round would not draft for it
                continue
            eligible = True
        if self._plain_stamp is not None:
            self._lane_prev = None  # the next lane round follows a plain step's settling: its period says nothing about the round
        if hard:
            plain = False
        elif not eligible:
            plain = bool(self.rows)  # nothing to draft for
        else:
            plain = self._plain_mode()
        self._plain_run = self._plain_run + 1 if plain else 0
        made = sum(r.generated for r in self.rows)
        if self._plain_stamp is not None and plain and self._plain_run >= 3:
            # steady state only (the step that leaves the lane carries its settling): the tokens a row committed since the previous
            # step over the time between the two steps; a plain step commits one, an MTP round several
            self._other_tokens = LANE_DECAY * self._other_tokens + (
                made - self._plain_made
            ) / max(1, len(self.rows))
            self._other_ms = (
                LANE_DECAY * self._other_ms + (now - self._plain_stamp) * 1000
            )
            self._rate_plain = self._other_tokens / self._other_ms
        self._plain_made = made
        self._plain_stamp = now if plain else None
        if plain:
            if self.head is not None:
                self.sync_head(self.rows)
            self.plain_steps += 1
            self._lane_prev = None
            self._lane_skip = 1
            if self._burst_left and self._burst_plain:
                self._burst_left -= 1
        return plain

    def _burst(self, plain: bool, length: int) -> bool:
        self._burst_left, self._burst_plain, self._steps_in_mode = length, plain, 0
        return plain

    def _explore_interval(self) -> int:
        """Steps in the faster mode between bursts of the other: a mode that is far behind is tried less often (a burst of the slower mode
        costs what it loses, so the interval grows with the square of the rate ratio), and one close behind is tried every EXPLORE_EVERY."""
        fast, slow = sorted(
            (self._rate_plain or 1e-9, self._rate_lane or 1e-9), reverse=True
        )
        return int(
            min(EXPLORE_EVERY * max(1.0, (fast / slow) ** 2), 16 * EXPLORE_EVERY)
        )

    def _plain_mode(self) -> bool:
        """The mode of this step from the measured rates (see ``wants_plain``)."""
        if self._burst_left > 0:
            return self._burst_plain
        if self._rate_plain is None:
            return self._burst(True, PLAIN_BURST)
        if self._rate_lane is None or self._lane_samples < LANE_SAMPLES:
            return self._burst(False, LANE_BURST)
        if self._rate_lane > SWITCH_MARGIN * self._rate_plain:
            self._incumbent_plain = False
        elif self._rate_plain > SWITCH_MARGIN * self._rate_lane:
            self._incumbent_plain = True
        self._steps_in_mode += 1
        if self._steps_in_mode >= self._explore_interval():
            other_is_plain = not self._incumbent_plain
            return self._burst(
                other_is_plain, PLAIN_BURST if other_is_plain else LANE_BURST
            )
        return self._incumbent_plain

    def abort_window(self, row) -> None:
        """Undo the open window of the row: its speculative cache transaction is aborted."""
        held = self._held.pop(id(row), None)
        if held is not None:
            held[0][2].abort()

    def commit_window(self, row, path) -> None:
        """Keep the first ``len(path)`` positions: the window's speculative cache transaction commits them."""
        res, prepared = self._held.pop(id(row))
        res[2].commit(len(path))
        row.n += len(path)
        if prepared == "plain":
            # a plain step the driver ran (``forward``): the lane's drafter ring catches up from these features later
            feats = mx.concatenate(res[1], axis=-1)[:, : len(path)]
            mx.async_eval(
                feats
            )  # drop the forward's graph: the stash must not pin the step's cache buffers
            self._defer_ring(row, feats)

    def __init__(self, model, draft, kv_format: str = "bf16"):
        if draft is None:
            raise ValueError(
                "FlashNextDFlash needs a drafter (spec off is FlashNextBatch)"
            )
        if kv_format != "bf16":
            raise ValueError(
                f"YUNSHU_KV_PRECISION={kv_format} is not available for Flash-Next on the round driver"
            )
        super().__init__(model, draft, kv_format)
        self.lm = getattr(model, "language_model", model)
        # row -> target features of plain rounds not yet appended to its drafter ring (see ``_defer_ring``)
        self._stash: dict[int, list] = {}
        self._plain_stamp = None  # when the previous driver-run plain step began (its period is the cycle)
        self.plain_steps = 0
        self._rate_plain = (
            None  # tokens per ms a row, the pipelined plain step as measured
        )
        self._rate_lane: float | None = (
            None  # the same for lane rounds (tokens a row commits per round over the period between rounds)
        )
        self._lane_samples = 0
        self._lane_tokens = 0.0
        # the MTP head of a dmtp lane (set by the family adapter) and, per row, the committed positions it has not absorbed yet
        self.head = None
        self._pending: dict[int, list[tuple[mx.array, mx.array]]] = {}
        self._other_tokens = 0.0
        self._other_ms = 0.0
        self._plain_made = 0
        self._lane_ms = 0.0
        self._lane_skip = 0
        self._lane_prev = (
            None  # (start of the previous lane round, tokens it committed in all)
        )
        self._burst_left = 0
        self._burst_plain = True
        self._incumbent_plain = False
        self._steps_in_mode = 0
        self.lane_rounds = 0
        self._plain_run = 0  # consecutive plain steps so far: the first interval is the unqueued step's, not the steady period
        self.plain_now = (
            False  # set by the driver each step: this step is the driver's plain step
        )

    @property
    def positions(self) -> int:
        """Masked drafter positions of a round: its trained block minus the root."""
        return max(1, min(PROPOSALS, int(self.draft.config.block_size) - 1))

    @staticmethod
    def _copyable(row) -> bool:
        """A row whose window may be a copy chain: greedy, unguided, no generic processors (the chain verify
        then compares exact top-1, so spec on == spec off as for the drafter's chain)."""
        return row.keyed is None and row.req.guide is None and not row.generic

    def _chain(self, dh, anchor, row) -> mx.array:
        """The row's draft chain ``[positions]`` from the drafter's hidden rows ``dh`` [1, P, H]: the best
        candidate at each depth. A greedy row walks the drafter's trained candidate selector (``selector_chain``) when it has one, else reads the head's argmax,
        without the candidate selector a tree needs; a keyed row takes the coupled candidates' best."""
        if row.keyed is None:
            if hasattr(self.draft, "candidate_selector"):
                return selector_chain(self.draft, dh, anchor)
            vocab = getattr(self.draft, "_draft_vocab", None)
            subset = (
                vocab.logits_subset(dh)
                if vocab is not None
                and self.draft.config.final_logit_softcapping is None
                else None
            )
            if subset is not None:
                logits, ids = subset
                return (
                    mx.take(ids, mx.argmax(logits, axis=-1))
                    .astype(mx.int32)
                    .reshape(-1)
                )
            return mx.argmax(self.draft._logits(dh)[0], axis=-1).astype(mx.int32)
        lat = dflash_tree.lattice_from_hidden(
            self.draft,
            dh,
            anchor,
            keyed=row.keyed,
            committed=row.generated,
            penalty=row.penalty,
        )
        return cast(mx.array, lat.cands[:, 0].astype(mx.int32))

    def _budget(self, row) -> NodeBudget:
        found = self.budgets.get(id(row))
        if found is None:
            found = self.budgets[id(row)] = NodeBudget(
                min(CHAIN_DEPTH, self.positions),
                floor=1,
                prior=self.mode_priors.prior(
                    getattr(row, "keyed", None) is not None, CHAIN_PRIOR
                ),
            )
        return found

    # ── the MTP head's deferred catch-up (dmtp) ──────────────────────────
    def _defer_head(self, row, tokens: list[int], hidden: mx.array) -> None:
        """A lane round commits positions the MTP head has not seen: keep each one's next token and the target's HC state (what the head reads
        at a position) until an MTP round needs the head, like ``_defer_ring`` does for the drafter ring. The lane round's own drafts are
        dropped: they came from the drafter, and the head drafts the next MTP window from its own state."""
        mx.async_eval(
            hidden
        )  # drop the round's graph: the pending list must not pin its cache buffers
        self._pending.setdefault(id(row), []).append(
            (mx.array(tokens, dtype=mx.int32), hidden)
        )
        row.draft_dev, row.nd, row.drafts = None, 0, []

    def sync_head(self, rows) -> None:
        """Bring the head caches of ``rows`` level with their target caches: absorb the pending positions in order and leave each row's head
        state at its last position (``head_state``: the next MTP round drafts from it)."""
        head = self.head
        for row in rows:
            chunks = self._pending.pop(id(row), None)
            if not chunks or row.hslot is None:
                continue
            tokens = (
                chunks[0][0]
                if len(chunks) == 1
                else mx.concatenate([c[0] for c in chunks])
            )
            hidden = (
                chunks[0][1]
                if len(chunks) == 1
                else mx.concatenate([c[1] for c in chunks], axis=0)
            )
            cache = head.caches[id(row)]
            head._sync(cache, row.hn)
            for lo in range(0, int(tokens.shape[0]), HEAD_FEED):
                _mixed, state = head._step(
                    cache,
                    tokens[None, lo : lo + HEAD_FEED],
                    hidden[None, lo : lo + HEAD_FEED],
                    row.req.rope_delta,
                )
            row.hn += int(tokens.shape[0])
            row.head_state = state[0, -1]
            mx.async_eval(row.head_state, *flashnext.cache_arrays(cache))

    # ── the drafter ring's deferred catch-up ─────────────────────────────
    def _defer_ring(self, row, feats: mx.array) -> None:
        """A round that drafted nothing keeps the accepted positions' target features instead of appending them
        to the row's drafter ring: the append (the context projections of every drafter layer and the ring writes)
        is drafter work, and a round that does not draft pays none of it. ``_flush_ring`` appends them, in order,
        before the row's ring is next read."""
        self._stash.setdefault(id(row), []).append(feats)

    def _flush_ring(self, row) -> None:
        chunks = self._stash.pop(id(row), None)
        if not chunks:
            return
        feats = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=1)
        total = int(feats.shape[1])
        ring = self.rings[id(row)]
        if total > self.keep:
            # everything the ring held is older than its window now: start a fresh ring from the last window
            feats, total = feats[:, -self.keep :], self.keep
            ring = self.rings[id(row)] = dflash_ring.Ring(
                self.draft, self.keep + 64, self.keep
            )
            ring.pos = mx.array([0], dtype=mx.int32)
        for lo in range(0, total, RING_CHUNK):
            part = feats[:, lo : lo + RING_CHUNK]
            ring.append(
                self.draft, part, mx.array([int(part.shape[1])], dtype=mx.int32)
            )

    def leave(self, rows):
        for row in rows:
            budget = self.budgets.get(id(row))
            if budget is not None:
                logger.info("Round driver DFlash budget: %s", budget.summary())
            logger.info(
                "Round driver DFlash decisions: %d plain steps, %d lane rounds; tokens per ms a row: plain %s, lane %s; incumbent %s",
                self.plain_steps,
                self.lane_rounds,
                "-" if self._rate_plain is None else f"{self._rate_plain:.4f}",
                "-" if self._rate_lane is None else f"{self._rate_lane:.4f}",
                "plain" if self._incumbent_plain else "lane",
            )
            self._stash.pop(id(row), None)
            self._pending.pop(id(row), None)
        self._lane_prev = None
        self._plain_stamp = None
        super().leave(rows)

    # ── membership ───────────────────────────────────────────────────────
    def join(self, rows):
        self._lane_prev = None  # a period must not span a change of rows (or the idle time between requests)
        self._plain_stamp = None
        for row in rows:
            hidden = self.hidden.pop(id(row), None)
            ring = dflash_ring.Ring(self.draft, self.keep + 64, self.keep)
            count = 0 if hidden is None else int(hidden.shape[1])
            # window-relative drafter positions, like the Qwen3.5 batch's ring
            ring.pos = mx.array([0], dtype=mx.int32)
            if count:
                ring.append(self.draft, hidden, mx.array([count], dtype=mx.int32))
            self.rings[id(row)] = ring
            if self.copy_rows is None and (
                depth := setting_depth(flashnext.COPY_DEPTH)
            ):
                # YUNSHU_SPEC_COPY_ROWS; the cap is the widest chain the verify is certified bit-equal to plain decode for
                self.copy_rows = CopyRows(depth, label="Flash-Next DFlash")
            row.slot = id(row)
            self.rows.append(row)

    # ── one step ─────────────────────────────────────────────────────────
    def step(self, driver) -> list[Event]:
        if self._burst_left and not self._burst_plain:
            self._burst_left -= 1
        rows = list(self.rows)
        events: list[Event] = []
        for start in range(0, len(rows), flashnext.PACK_ROWS):
            events.extend(
                self._step_rows(driver, rows[start : start + flashnext.PACK_ROWS])
            )
        return events

    def _queue_next(self, rows, windows, results, draws, nodes) -> set:
        """Greedy drafting rows (no guide / budget / force / report): take each row's accepted prefix on the device, append its features to its
        drafter ring and queue the next round's chains, all before the host reads the verify back (the Qwen3.5 batch's next-round
        pipelining). Several rows share one batched drafter forward. Returns the rows whose ring was appended here."""
        eligible = []
        for b, r in enumerate(rows):
            _target, _lp, extra = draws[b]
            if (
                not r.drafting
                or r.force
                or r.keyed is not None
                or r.req.guide is not None
                or r.req.budget is not None
                or not nodes[b]
                or extra is not None
                or r.req.logprobs
            ):
                continue
            eligible.append(b)
        if not eligible:
            return set()
        bonuses, rings = [], []
        for b in eligible:
            r, w, res = rows[b], windows[b], results[b]
            used, bonus = walk_on_device(
                w.reshape(-1), draws[b][0].reshape(-1).astype(mx.int32)
            )
            self._flush_ring(r)
            ring = self.rings[id(r)]
            ring.append(self.draft, mx.concatenate(res[1], axis=-1), used)
            bonuses.append(bonus)
            rings.append(ring)
        if len(eligible) == 1:
            hidden = [
                dflash_ring.draft_hidden(
                    self.draft, rings[0], bonuses[0], self.positions
                )
            ]
        else:
            batched = dflash_ring.draft_hidden_batch(
                self.draft, rings, mx.concatenate(bonuses), self.positions
            )
            hidden = [batched[j : j + 1] for j in range(len(eligible))]
        chains = [
            self._chain(hidden[j], bonuses[j], rows[b]) for j, b in enumerate(eligible)
        ]
        mx.async_eval(*chains)
        for j, b in enumerate(eligible):
            self.prebuilt[id(rows[b])] = chains[j]
        return {id(rows[b]) for b in eligible}

    def _step_rows(self, driver, rows) -> list[Event]:
        from yunshu_engine import gpu_window
        from yunshu_engine.arch.qwen35.tree_verify import TreeShape
        from yunshu_engine.round_driver.contracts import Item

        # the round profile / GPU window hooks the Qwen3.5 batch has (round_profile suite evidence)
        prof = self.prof
        if not prof.on:
            gpu_window.tick(
                capture_kernels=False
            )  # timeline-only mode must never replay kernels on live cache buffers
        prof.begin()
        t_start = time.perf_counter()
        if self._lane_prev is not None:
            start, tokens = self._lane_prev
            if self._lane_skip:
                self._lane_skip -= 1  # the first period after a plain step carries the ring's catch-up and an unqueued chain
            else:
                # a ratio of decayed sums, not an average of per-round ratios: tokens per round vary from 1 to the full window
                self._lane_tokens = LANE_DECAY * self._lane_tokens + tokens / max(
                    1, len(rows)
                )
                self._lane_ms = LANE_DECAY * self._lane_ms + (t_start - start) * 1000
                self._rate_lane = self._lane_tokens / self._lane_ms
                self._lane_samples += 1
        round_tokens = 0
        self.lane_rounds += 1
        rooms = []
        forced = {}
        copies: dict[int, list[int]] = {}
        # rows whose width the cost-aware budget chose: a plain step (width 0) is a measurement of the budget's cost too
        budgeted: set[int] = set()
        for b, r in enumerate(rows):
            run = driver._forced_window(r, flashnext.PACK_ROWS)
            if run:
                forced[b] = run
                rooms.append(len(run))
                continue
            room = max(0, r.req.max_tokens - r.generated - 1)
            if not r.drafting or r.force or _plain_guided(r) or not room:
                rooms.append(0)
                continue
            copied = self.copy_rows.propose(r) if self.copy_rows is not None else []
            if copied:
                copies[b] = copied
                rooms.append(len(copied))
            else:
                budgeted.add(b)
                # the budget sizes the window; whether to draft at all is the mode's (measured) choice, so a width of 0 is not asked for
                width = self._budget(r).choose(room, r.done + r.generated)
                rooms.append(min(width, room, self.positions))
        nodes = fair_nodes(rooms, budget=flashnext.PACK_ROWS, turn=self.turn)
        self.turn += 1
        prof.mark("plan")
        gpu_window.mark(
            "dflash.plan"
            # the GPU window charges idle time to the host segment named after its opening mark
        )
        live = [b for b, n in enumerate(nodes) if n and b not in forced]
        copies = {b: c for b, c in copies.items() if b in live}
        chains: dict[int, mx.array] = {}
        ready = {b: self.prebuilt.pop(id(rows[b]), None) for b in live}
        self.prebuilt.clear()  # a row without a drafted round drops its queued chain
        fresh = [b for b in live if ready[b] is None and b not in copies]
        for b in fresh:
            self._flush_ring(rows[b])
        if fresh:
            pend = mx.array([rows[b].pending for b in fresh], dtype=mx.int32)
            hs = dflash_ring.draft_hidden_batch(
                self.draft,
                [self.rings[id(rows[b])] for b in fresh],
                pend,
                self.positions,
            )
            for j, b in enumerate(fresh):
                ready[b] = self._chain(hs[j : j + 1], pend[j : j + 1], rows[b])
        prof.mark("draft", *[c for c in ready.values() if c is not None])
        gpu_window.mark("dflash.prebuild")
        for b in live:
            chains[b] = (
                mx.array(copies[b][: nodes[b]], dtype=mx.int32)
                if b in copies
                else ready[b][: nodes[b]]
            )
        for b, run in forced.items():
            chains[b] = mx.array(run[: nodes[b]], dtype=mx.int32)
        windows = []
        for b, r in enumerate(rows):
            pend = mx.array([r.pending], dtype=mx.int32)
            windows.append(
                mx.concatenate([pend, chains[b]])[None] if b in chains else pend[None]
            )
        results = flashnext.chain_forward(
            self.lm,
            windows,
            [r.cache for r in rows],
            [flashnext.media_of(r) for r in rows],
            self.capture_ids,
        )
        committed_rows: set[int] = set()
        events: list[Event] = []
        prof.mark("verify", *[res[0][0] for res in results])
        gpu_window.mark("dflash.verify")
        try:
            packed = flashnext.logits(
                self.lm, mx.concatenate([res[0][0] for res in results], axis=0)
            )
            draws, at = [], 0
            shapes = [TreeShape(list(range(-1, int(w.shape[1]) - 1))) for w in windows]
            for b, (r, w, res, shape) in enumerate(
                zip(rows, windows, results, shapes, strict=True)
            ):
                n = int(w.shape[1])
                row_logits = packed[at : at + n]
                at += n
                if b in forced or not r.drafting or r.force or _plain_guided(r):
                    it = Item("d", r, at=0, count=n, tokens=w)
                    _, targets, extra = driver._draw(
                        [it], res[0][0], target_logits=row_logits
                    )[0]
                    draws.append((targets, None, extra))
                    continue
                drawn = row_logits[None]
                if r.req.guide is not None and masks_every_row(r.req.guide):
                    from yunshu_engine.constrained_spec import plan_tree
                    from yunshu_engine.tool_call_grammar import apply_bitmask

                    masks = plan_tree(
                        r.req.guide,
                        w.reshape(-1).tolist(),
                        shape.parents_array().tolist(),
                    )
                    drawn = apply_bitmask(drawn[0], masks)[None]
                if r.generic:
                    from yunshu_engine.round_driver.contracts import window_processed

                    drawn = window_processed(
                        r.req.processors,
                        drawn[0],
                        r.context,
                        r.generated,
                        w.reshape(-1).tolist(),
                        shape.parents_array().tolist(),
                    )[None]
                    penalty = None
                else:
                    for p in r.req.processors:
                        if p is not r.penalty:
                            drawn = p.pure_at(r.generated, drawn)
                    penalty = r.penalty
                targets, lp = keyed_sampling.tree_target_rows(
                    drawn,
                    shape,
                    r.generated,
                    r.keyed,
                    SimpleNamespace(logprobs=r.req.logprobs),
                    penalty,
                    w,
                )
                draws.append((targets, lp, None))
            mx.async_eval(*[d[0] for d in draws])
            walked = self._queue_next(rows, windows, results, draws, nodes)
            mean_width = round(
                sum(nodes) / max(1, len(nodes))
            )  # the pack's mean drafts a row: what a multi-row round's time is filed under
            gpu_window.mark("dflash.readback")
            for b, (r, w, res, (target, lp, extra)) in enumerate(
                zip(rows, windows, results, draws, strict=True)
            ):
                toks = [int(t) for t in cast(list[int], w.reshape(-1).tolist())]
                targets = [int(t) for t in target.reshape(-1).tolist()]
                accepted = accept(toks[0], Proposal(tuple(toks[1:])), targets)
                path = list(accepted.path)
                committed = list(accepted.tokens)
                used = emit_path(
                    driver,
                    r,
                    path,
                    committed,
                    extra,
                    lp,
                    events,
                    stop_plain=b not in forced and _plain_guided(r),
                )
                self.hold(r, res, None)
                self.commit_window(r, range(used))
                if self.head is not None and r.hslot is not None and not r.finished:
                    self._defer_head(r, committed[:used], res[0][0][:used])
                committed_rows.add(id(r))
                round_tokens += used
                drafted = len(toks) - 1
                count_round(self.stats, r, drafted, used, b in copies)
                observe_round(driver, r, drafted, used)
                vocab = getattr(self.draft, "_draft_vocab", None)
                if vocab is not None:
                    vocab.learn(committed[:used])
                if drafted or b in budgeted:
                    self._budget(r).observe(
                        drafted,
                        range(min(max(0, used - 1), drafted)),
                        (time.perf_counter() - t_start) * 1000,
                        first=r.generated - used == 1,
                        cost_key=mean_width if len(rows) > 1 else None,
                    )
                if id(r) in walked:
                    self.stats[id(r)]["queued"] = self.stats[id(r)].get("queued", 0) + 1
                    if not r.finished and used != len(path):
                        raise RuntimeError(
                            "round driver: a pipelined Flash-Next DFlash row was cut short"
                        )
                    if r.finished:
                        self.prebuilt.pop(id(r), None)
                elif not r.finished:
                    feats = mx.concatenate(res[1], axis=-1)[:, :used]
                    if not drafted:
                        self._defer_ring(r, feats)
                    else:
                        self._flush_ring(r)
                        self.rings[id(r)].append(
                            self.draft, feats, mx.array([used], dtype=mx.int32)
                        )
        except BaseException:
            for r, res in zip(rows, results, strict=True):
                if id(r) not in committed_rows:
                    self.hold(r, res)
                    self.abort_window(r)
            raise
        gone = [r for r in rows if r.finished]
        gpu_window.mark("dflash.tree_commit")
        prof.mark("commit", *self.arrays())
        prof.end([id(r) for r in rows], None)
        for r in gone:
            prof.finish(id(r))
            st = self.stats.pop(id(r), None)
            if st and st["rounds"]:
                logger.info(
                    "Round driver DFlash row: %d rounds, %.2f tokens/round, %.1f nodes/round, "
                    "%d copy rounds (%.2f tokens/copy round); %d next chains queued before the readback; accepted-length histogram %s",
                    st["rounds"],
                    st["used"] / st["rounds"],
                    st["nodes"] / st["rounds"],
                    st["copy"],
                    st["copy_used"] / max(1, st["copy"]),
                    st.get("queued", 0),
                    st["hist"],
                )
        driver.rows = [r for r in driver.rows if not r.finished]
        driver._release(gone)
        mx.async_eval(*self.arrays(), *self.prebuilt.values())
        # a row's first rounds carry the prefill-to-decode switch and warm-up: no period is read from them
        warm = min((r.generated for r in rows), default=0) > FIRST_ROUNDS
        self._lane_prev = (t_start, round_tokens) if warm else None
        driver.steps += 1
        gpu_window.mark("dflash.return")
        return events
