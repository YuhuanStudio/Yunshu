"""Round driver, generic layer: block drafters (DSpark, DFlash2) read the target's tap hiddens per row.

A block drafter declares ``taps`` (target layers whose hiddens it reads). The layer then captures them on
every upstream call of its row: the prompt's last ``window`` positions (``absorb`` at the end of prefill) and
the kept positions of every decode step. The drafter is per row (``lone_only`` False), so concurrent rows
draft side by side and each row's tokens equal the plain loop. The drafter below is an oracle with
deliberate misses; what is pinned is the plumbing: which hidden rows reach ``absorb``, that rejected
positions never do, and solo == concurrent.
"""

from __future__ import annotations

import pytest

from tests.support.round_driver_block_drafter_support import (  # noqa: F401,F811
    Handle,
    TapLM,
    _driver,
    _req,
)
from tests.support.round_driver_generic_support import (  # noqa: F401,F811
    TinyLM,
    cpu_and_clear_log,
    prompt_kwargs,
)

pytest.importorskip("mlx_vlm")

from tests.support.round_driver_generic_support import (  # noqa: E402
    _Out,
    make,
    prompt,
    reference,
    run,
    tokens,
)
from yunshu_engine.round_driver.ngram import NgramDrafter  # noqa: E402

TAPS = (0, 1)


class Oracle(NgramDrafter):
    """Proposes the true greedy continuation, with a wrong second draft on every third proposal."""

    name = mode = "block-oracle"
    lone_only = False
    taps = TAPS
    window = 6

    def __init__(self, ref, prompt_len):
        super().__init__("oracle", proposer=object())
        self.ref, self.prompt_len = ref, prompt_len
        self.k = 3
        self.absorbed: list[int] = []  # rows per absorb call
        self.rows = []
        self.calls = 0

    def observe_step(self, length, seconds):
        """A fixed step cost per window length: the real one is wall time, which moves the window depth with machine load."""
        self.steps += 1
        if self.steps > 1:
            self.cost.observe(length, 10.0 + 0.5 * length)

    def absorb(self, hidden):
        self.absorbed.append(int(hidden.shape[0]))
        self.rows.append(hidden)

    def _propose(self, context, room):
        g = len(context) - self.prompt_len
        out = list(self.ref[g : g + room])
        self.calls += 1
        if self.calls % 3 == 0 and len(out) > 1:
            out[1] = (out[1] + 1) % 64
        return out


def test_prompt_tail_and_kept_positions_reach_the_drafter():
    lm = TapLM()
    ids = prompt(14)
    n = 30
    ref = reference(lm, ids, n + 8)
    o = Oracle(ref, len(ids))
    h = Handle()
    out = run(_driver(lm, [o]), [_req(lm, ids, n, h)])
    assert tokens(out, h) == ref[:n]
    # first absorb: the prompt's last ``window`` positions; then only kept positions, every one exactly once
    assert o.absorbed[0] == o.window
    assert all(rows.shape[1] == len(TAPS) * 32 for rows in o.rows)
    assert h.stats.spec_accepted > 0 and h.stats.spec_drafted > h.stats.spec_accepted
    # rows absorbed == positions the target cache holds (rejected draft positions never reach the ring)
    assert sum(o.absorbed[1:]) == n - 1


def test_concurrent_rows_draft_side_by_side_and_equal_solo():
    lm = TapLM()
    prompts = [prompt(12, 1), prompt(15, 2)]
    n = 24
    refs = [reference(lm, p, n + 8) for p in prompts]
    oracles = [Oracle(r, len(p)) for r, p in zip(refs, prompts, strict=True)]
    hs = [Handle(), Handle()]
    d = _driver(lm, oracles)
    out = run(d, [_req(lm, p, n, h) for p, h in zip(prompts, hs, strict=True)])
    for r, h in zip(refs, hs, strict=True):
        assert tokens(out, h) == r[:n]
    # both rows drafted while the other row was decoding (before this change: one row at a time)
    assert all(h.stats.spec_rounds > 0 for h in hs)
    assert all(o.calls > 0 for o in oracles)


def test_a_row_without_taps_captures_nothing():
    lm = TapLM()
    ids = prompt(10)
    d = make(lm)
    h = Handle()
    out = run(d, [_req(lm, ids, 8, h)])
    assert tokens(out, h) == reference(lm, ids, 8)
    assert d.batch.taps == [None]


_ = _Out  # re-exported fixtures keep the import used


def test_driver_drafted_counter_follows_a_block_drafter_row():
    lm = TapLM()
    ids = prompt(14)
    n = 30
    ref = reference(lm, ids, n + 8)
    h = Handle()
    d = _driver(lm, [Oracle(ref, len(ids))])
    run(d, [_req(lm, ids, n, h)])
    assert h.stats.spec_drafted > 0
    assert (
        d.drafted == h.stats.spec_drafted
    )  # read 0 before: only the head's chain counted it
    assert d.accepted == h.stats.spec_accepted
