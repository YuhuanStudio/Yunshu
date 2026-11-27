"""Kill tests for surviving mutants in yunshu_engine/sampler_math.py (numpy only, no mlx)."""

from __future__ import annotations

import math

import numpy as np

from yunshu_engine import sampler_math as sm


def _dry_index(seq, **kw):
    idx = sm.DryIndex()
    idx.extend(seq)
    return idx


def test_dry_base_zero_disables_penalty():
    # base 0 is not a valid DRY base: no penalty (mutant base<0 lets 0.0**k through)
    ctx = [1, 2, 3, 1, 2]
    assert sm.dry_penalties(ctx, 1.0, 0.0, 2) == {}
    assert _dry_index(ctx).penalties(1.0, 0.0, 2) == {}


def test_dry_last_n_one_leaves_no_window():
    # last_n=1 leaves one token: nothing to match
    idx = _dry_index([1, 2, 1, 2])
    assert idx.penalties(1.0, 2.0, 2, last_n=1) == {}
    assert sm.dry_penalties([1, 2, 1, 2], 1.0, 2.0, 2, last_n=1) == {}


def test_dry_two_token_context_is_matched():
    # [7, 7] with allowed_length 1: the repeat of 7 is a real match (n == 2 must not return early)
    assert sm.dry_penalties([7, 7], 1.0, 2.0, 1) == {7: 1.0}
    assert _dry_index([7, 7]).penalties(1.0, 2.0, 1) == {7: 1.0}


def test_dry_match_length_cap_is_float_limit_plus_allowed():
    # a run of one token longer than the cap: the tracked match length stops at the cap
    cap = int(sm._FLOAT_MAX_LOG / math.log(2.0)) + 2
    ctx = [1] * 300
    expect = {1: 1.0 * 2.0 ** (cap - 2)}
    assert sm.dry_penalties(ctx, 1.0, 2.0, 2) == expect
    assert _dry_index(ctx).penalties(1.0, 2.0, 2) == expect


def test_dry_index_reused_across_gram_lengths_matches_fresh():
    # the same index asked for allowed_length 2 then 3 must answer like a fresh index
    seq = [1, 2, 3, 1, 2, 3, 1, 2, 3, 9, 1, 2, 3]
    idx = _dry_index(seq)
    idx.penalties(1.0, 2.0, 2)
    assert idx.penalties(1.0, 2.0, 3) == _dry_index(seq).penalties(1.0, 2.0, 3)


def test_mirostat_keeps_tokens_whose_surprise_equals_mu():
    # a token whose surprise is exactly mu is kept (surprise > mu drops only the strictly more surprising)
    row = np.log(np.array([0.5, 0.25, 0.25]))
    finite = np.isfinite(row)
    probs = np.where(finite, np.exp(row - row[finite].max()), 0.0)
    probs /= probs.sum()
    order = np.argsort(-probs, kind="stable")
    sp = probs[order]
    mu = float(-np.log2(sp[1]))  # the same expression pick() evaluates
    drawn = set()
    for seed in range(60):
        st = sm.MirostatV2(tau=5.0, eta=0.0, seed=seed)  # eta 0: mu stays put
        st.mu = mu
        drawn.add(st.pick(row))
    assert drawn != {int(order[0])}, (
        "tokens at surprise == mu must stay in the candidate set"
    )
