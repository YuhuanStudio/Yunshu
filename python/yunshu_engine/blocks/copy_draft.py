# Upstream (inspired): oMLX patches/mlx_lm_mtp/context_copy.py (Apache-2.0) @ 0.7.1 (copy window replaces the MTP chain in a round)
"""Prompt-copy windows for any layer that verifies a drafted chain: one block, every family.

Agent and code-editing text repeats its own context; the tokens that followed the longest earlier occurrence of the
current tail are then a better draft than a head's one or two tokens (or a drafter's block). A copy round replaces the
model's draft of that round with the copied run (the proposer is ``copy_drafter.CopyDrafter``); the target's exact
verify judges every copied token, so the committed stream is the plain one whatever is proposed.

What a layer declares is a capability, never a model name: ``depth`` (the widest chain its verify is certified
bit-equal to plain decode for) and, per drafter kind, whether sampled rows may copy and the match length that pays.
The round driver asks ``CopyRows.propose`` for the rows of a head draft (``RoundDriver._draft``); a drafter batch that
owns its step (the DFlash rows) asks it for its own rows. Outcomes are read back lazily: a row's context grows by what
a round committed, so the next call finds how many copied tokens landed (the committed run is the accepted prefix plus
the target's own token) without a hook in the round loop, and the index follows the context whoever drafted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from yunshu_engine import engagement, settings
from yunshu_engine.copy_drafter import CopyConfig, CopyDrafter
from yunshu_engine.round_driver import spec_round

logger = logging.getLogger(__name__)

# backward-matching tokens a copy needs against a head chain of one or two tokens. oMLX measured 8-11 token matches on
# Flash-Next (chat, long-context replies) accepting fewer tokens than the head chain they replace, 12 and longer winning.
HEAD_MIN_MATCH = 12
# widest copied run of the model-free rows (generic / dense layers): their window is one upstream forward on the one-token
# arithmetic, bitwise equal to plain decode at any width; the depth is the Flash-Next head's, not a measured optimum
WINDOW_DEPTH = 7


@dataclass
class _Track:
    copier: CopyDrafter
    # the copy run of the open round (empty: a model round)
    proposed: list[int] = field(default_factory=list)
    engaged: bool = False  # a copy run was proposed for this request (counted once)
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0


def setting_depth(limit: int) -> int:
    """Copy drafts per round: ``YUNSHU_SPEC_COPY_ROWS`` (verify rows - 1; below 3 rows copy is off) capped at ``limit``,
    the chain width the layer's verify is certified bit-equal to plain decode for."""
    rows = int(settings.get("YUNSHU_SPEC_COPY_ROWS"))
    return min(int(limit), rows - 1) if rows >= 3 else 0


class CopyRows:
    """Per-row copy state of one drafter (a head, or a drafter batch)."""

    def __init__(
        self,
        depth: int,
        *,
        min_match: int | None = None,
        sampled: bool = False,
        guided: bool = False,
        needs_head: bool = True,
        tentative: int | None = None,
        label: str = "row",
    ):
        """``depth``: widest copy run. ``min_match``: backward-matching tokens a copy needs (None: the proposer's own
        default). ``sampled``: keyed-sampler rows may copy too (their verify compares through the keyed sampler).
        ``guided``: rows with a guide or generic processors may copy too (their verify masks every position).
        ``needs_head``: only rows with a draft head (``row.drafting``) copy; False where the caller has already
        chosen the rows (the model-free n-gram rows of the generic and dense layers).
        ``tentative``: a first-round or short-match run is cut to this many tokens."""
        self.depth = int(depth)
        self.config = (
            CopyConfig() if min_match is None else CopyConfig(min_match=min_match)
        )
        self.sampled = sampled
        self.guided = guided
        self.needs_head = needs_head
        self.tentative = tentative
        self.label = label
        self.rows: dict[int, _Track] = {}

    def copyable(self, row: Any) -> bool:
        """Unguided rows with no generic processors and no forced token (a sampled row only where the verify keys it,
        a guided one only where the verify masks every position):
        the exact compare judges the copy, so spec on == spec off as for the model's chain."""
        return (
            (row.drafting or not self.needs_head)
            and not row.force
            and (self.sampled or row.keyed is None)
            and (self.guided or (row.req.guide is None and not row.generic))
        )

    def propose(self, row: Any, cap: int | None = None) -> list[int]:
        """The copy run this row's next window verifies (``[]``: the model's own draft), at most ``cap`` tokens. Called
        once per round for every row the drafter drafts for, so the index follows the row's context."""
        if not self.depth:
            return []
        track = self.rows.get(id(row))
        if track is None or len(track.copier.ctx) > len(row.context):
            track = self.rows[id(row)] = _Track(
                CopyDrafter(self.config, max_draft=self.depth)
            )
            track.copier.extend(row.context)
        else:
            self._settle(track, row)
        track.proposed = []
        room = row.req.max_tokens - row.generated - 1
        width = min(self.depth, room, self.depth if cap is None else cap)
        if width < 2 or not self.copyable(row):
            return []
        run = track.copier.draft(width)
        if (
            run
            and self.tentative
            and (
                row.generated == 1
                or track.copier.last_match < track.copier.cfg.confident_match
            )
        ):
            run = run[: self.tentative]
        track.proposed = run
        if run and not track.engaged:
            track.engaged = True
            engagement.count("copy_rounds")
        return list(run)

    def _settle(self, track: _Track, row: Any) -> None:
        """Read the finished round's outcome off the context it grew and feed the copier."""
        new = row.context[len(track.copier.ctx) :]
        if not new:
            return
        if track.proposed:
            run = track.proposed
            landed = 0
            while landed < min(len(run), len(new) - 1) and new[landed] == run[landed]:
                landed += 1
            track.copier.observe_copy(len(run), landed)
            track.rounds += 1
            track.drafted += len(run)
            track.accepted += landed
            spec_round.count_copy_round(row.req.handle, len(new))
        else:
            track.copier.observe_model(len(new))
        track.copier.extend(new)

    def drop(self, rows: list) -> None:
        for row in rows:
            track = self.rows.pop(id(row), None)
            if track is not None:
                self._settle(track, row)  # the last round's outcome
            if track is not None and track.rounds:
                logger.info(
                    "Round driver %s copy: %d copy rounds, %d copied tokens proposed, %d accepted",
                    self.label,
                    track.rounds,
                    track.drafted,
                    track.accepted,
                )
