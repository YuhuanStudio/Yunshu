"""CopyProposer indexes its context append-only; a context that no longer extends what it indexed rebuilds the index."""

from __future__ import annotations

from yunshu_engine.round_driver.ngram import CopyProposer


def test_an_extended_context_proposes_from_the_copied_run():
    base = [(i * 7 + 3) % 50 + 100 for i in range(30)]
    p = CopyProposer()
    assert p.propose(base + base[:6])[:4] == base[6:10]


def test_a_rolled_back_tail_rebuilds_instead_of_proposing_from_stale_text():
    base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    p = CopyProposer()
    assert p.propose(base + [1, 2, 3])[:3] == [4, 5, 6]
    # the pending tail is rolled back and replaced: same length, different last token
    ctx = base + [1, 2, 99]
    assert p.propose(ctx) == []
    assert p.drafter.ctx == ctx


def test_a_shorter_context_rebuilds():
    p = CopyProposer()
    p.propose([5, 6, 7, 8, 5, 6])
    short = [5, 6, 7]
    p.propose(short)
    assert p.drafter.ctx == short


def test_a_replaced_tail_whose_last_token_coincides_rebuilds():
    base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    p = CopyProposer()
    p.propose(base + [1, 2, 3])
    ctx = base + [1, 9, 3]  # the token before the last changed, the last is the same
    p.propose(ctx)
    assert p.drafter.ctx == ctx
