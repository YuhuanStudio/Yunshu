"""typical-p, DRY and mirostat v2: ``sampler_math`` against straight-line transcriptions of llama.cpp's algorithms
(written independently of the vectorised code under test), plus the properties each sampler promises."""

from __future__ import annotations

import math

import numpy as np
import pytest

from yunshu_engine import sampler_math as sm


def _rows(seed: int, n: int = 40, vocab: int = 50):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=vocab) * rng.uniform(0.5, 4.0) for _ in range(n)]


# ── typical-p ────────────────────────────────────────────────────────────────


def _typical_reference(logits, p):
    """llama_sampler_typical: softmax, entropy, sort by |-log p - H|, keep until the cumulative mass > p."""
    probs = [math.exp(x - max(logits)) for x in logits]
    z = sum(probs)
    probs = [x / z for x in probs]
    ent = -sum(x * math.log(x) for x in probs if x > 0)
    order = sorted(range(len(probs)), key=lambda i: (abs(-math.log(probs[i]) - ent), i))
    kept, cum = set(), 0.0
    for i in order:
        kept.add(i)
        cum += probs[i]
        if cum > p:
            break
    return kept


@pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.9, 0.999])
def test_typical_keep_matches_the_reference(p):
    for row in _rows(1):
        got = set(np.flatnonzero(sm.typical_keep(row, p)).tolist())
        assert got == _typical_reference(list(row), p)


def test_typical_keep_always_keeps_one_and_ignores_removed_tokens():
    row = np.array([2.0, 1.0, -np.inf, 0.5, -np.inf])
    keep = sm.typical_keep(row, 1e-9)
    assert keep.sum() == 1
    assert not keep[2] and not keep[4]
    assert sm.typical_keep(row, 1.0).tolist() == [True, True, False, True, False]


def test_typical_keep_is_not_just_top_p():
    """A flat tail token can be more typical than the (very likely) top token: typical-p drops the top one."""
    logits = np.log(np.array([0.3] + [0.1] * 7))
    keep = sm.typical_keep(logits, 0.25)
    assert not keep[0]
    assert keep[1:].sum() == 3


# ── DRY ──────────────────────────────────────────────────────────────────────


def _dry_reference(ctx, mult, base, allowed, breakers):
    """Per candidate token: the longest repeated suffix it would extend (breakers end a match), then the penalty."""
    n, brk = len(ctx), set(breakers)
    if ctx[-1] in brk:
        return {}
    out = {}
    for cand in set(ctx):
        best = 0
        for i in range(n - 1):
            if ctx[i + 1] != cand:
                continue
            length = 0
            while (
                i - length >= 0
                and ctx[i - length] == ctx[n - 1 - length]
                and ctx[n - 1 - length] not in brk
            ):
                length += 1
            best = max(best, length)
        if best >= allowed:
            out[cand] = mult * base ** (best - allowed)
    return out


def test_dry_known_example():
    # "a b c d a b c": the next token d would extend the 3-token repeat "a b c"
    a, b, c, d = 1, 2, 3, 4
    ctx = [a, b, c, d, a, b, c]
    pen = sm.dry_penalties(ctx, 0.8, 1.75, 2)
    assert pen == {d: pytest.approx(0.8 * 1.75 ** (3 - 2))}


def test_dry_allowed_length_gates_the_penalty():
    ctx = [1, 2, 3, 4, 1, 2, 3]
    assert sm.dry_penalties(ctx, 1.0, 2.0, 4) == {}  # only a 3-token repeat: allowed
    assert sm.dry_penalties(ctx, 1.0, 2.0, 3) == {4: 1.0}
    assert sm.dry_penalties(ctx, 1.0, 2.0, 1) == {4: 4.0}


def test_dry_longest_match_wins_per_token():
    ctx = [9, 5, 7, 1, 2, 5, 8, 9, 5, 7, 1, 2, 5]
    pen = sm.dry_penalties(ctx, 1.0, 2.0, 1)
    assert pen[8] == 2.0 ** (6 - 1)  # "9 5 7 1 2 5" repeats (6 tokens), then 8
    ref = _dry_reference(ctx, 1.0, 2.0, 1, ())
    assert pen == ref


def test_dry_sequence_breaker_ends_a_match_and_mutes_a_breaker_last_token():
    ctx = [1, 2, 3, 4, 1, 2, 3]
    assert (
        sm.dry_penalties(ctx, 1.0, 2.0, 1, breakers=[3]) == {}
    )  # last token is a breaker
    # a breaker inside the repeat caps the match: "2 3" is the matched suffix, 1 is not reached through 2
    capped = sm.dry_penalties(ctx, 1.0, 2.0, 1, breakers=[2])
    assert capped == _dry_reference(ctx, 1.0, 2.0, 1, [2])
    assert capped[4] == 2.0 ** (
        1 - 1
    )  # only the last token itself (3) matched before the breaker 2


def test_dry_off_and_short_contexts():
    assert sm.dry_penalties([1, 2, 1, 2], 0.0, 1.75, 2) == {}
    assert sm.dry_penalties([5], 1.0, 1.75, 1) == {}
    assert sm.dry_penalties([], 1.0, 1.75, 1) == {}


def test_dry_matches_the_reference_on_random_contexts():
    rng = np.random.default_rng(7)
    for _ in range(60):
        ctx = rng.integers(0, 6, size=int(rng.integers(2, 60))).tolist()
        brk = rng.integers(0, 6, size=int(rng.integers(0, 3))).tolist()
        allowed = int(rng.integers(1, 5))
        got = sm.dry_penalties(ctx, 0.7, 1.5, allowed, brk)
        ref = _dry_reference(ctx, 0.7, 1.5, allowed, brk)
        assert got.keys() == ref.keys(), (ctx, brk, allowed)
        for k in got:
            assert got[k] == pytest.approx(ref[k])


def test_dry_last_n_looks_only_at_the_tail():
    ctx = [1, 2, 3, 9, 9, 9, 9, 1, 2]
    assert sm.dry_penalties(ctx, 1.0, 2.0, 2) == {3: 1.0}
    assert sm.dry_penalties(ctx, 1.0, 2.0, 2, last_n=4) == {}


def test_dry_penalty_does_not_overflow_on_a_long_repeat():
    ctx = [1, 2] * 3000
    pen = sm.dry_penalties(ctx, 1.0, 4.0, 2)
    assert all(math.isfinite(v) for v in pen.values())


# ── mirostat v2 ──────────────────────────────────────────────────────────────


def _mirostat_reference(rows, tau, eta, seed):
    rng = np.random.default_rng(seed)
    mu, picked = 2 * tau, []
    for logits in rows:
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
        kept = []
        for i in order:
            if -math.log2(probs[i]) > mu and kept:
                break
            kept.append(i)
        p = np.array([probs[i] for i in kept])
        p /= p.sum()
        j = int(rng.choice(len(kept), p=p))
        picked.append(kept[j])
        mu -= eta * (-math.log2(p[j]) - tau)
    return picked, mu


def test_mirostat_matches_the_reference_draw_for_draw():
    rows = _rows(3, n=60)
    state = sm.MirostatV2(tau=3.0, eta=0.2, seed=11)
    got = [state.pick(r) for r in rows]
    ref, mu = _mirostat_reference(rows, 3.0, 0.2, 11)
    assert got == ref
    assert state.mu == pytest.approx(mu)


def test_mirostat_is_deterministic_per_seed_and_rows_keep_their_own_mu():
    rows = _rows(5, n=30)
    a1 = [sm.MirostatV2(5.0, 0.1, 1).pick(r) for r in rows]
    a2 = [sm.MirostatV2(5.0, 0.1, 1).pick(r) for r in rows]
    assert a1 == a2
    s1, s2 = sm.MirostatV2(5.0, 0.1, 1), sm.MirostatV2(1.0, 0.5, 1)
    for r in rows:
        s1.pick(r)
    mu_before = s1.mu
    for r in rows:
        s2.pick(r)
    assert s1.mu == mu_before  # another row's state never touched this one
    assert s1.mu != s2.mu


def test_mirostat_truncates_by_surprise_and_keeps_at_least_one():
    row = np.log(np.array([0.7, 0.2, 0.05, 0.04, 0.01]))
    state = sm.MirostatV2(
        tau=1.0, eta=0.0, seed=0
    )  # mu = 2 bits: tokens rarer than 1/4 are dropped
    drawn = {state.pick(row) for _ in range(300)}
    assert drawn == {0}  # p=0.2 has surprise 2.32 > 2
    tiny = sm.MirostatV2(
        tau=0.01, eta=0.0, seed=0
    )  # mu = 0.02 bits: even the top token is too surprising
    assert {tiny.pick(row) for _ in range(20)} == {0}


def test_mirostat_steers_the_surprise_to_tau():
    rng = np.random.default_rng(0)
    state, surprises = sm.MirostatV2(tau=4.0, eta=0.1, seed=2), []
    for _ in range(3000):
        row = np.log(rng.dirichlet(np.full(200, 0.05)) + 1e-12)
        tok = state.pick(row)
        p = np.exp(row - row.max())
        p /= p.sum()
        surprises.append(-math.log2(p[tok]))
    assert abs(float(np.mean(surprises[1000:])) - 4.0) < 1.0


# ── DRY index: equal to the full scan, and the per-token cost follows matches not occurrences ─────────────────


@pytest.mark.parametrize("seed", range(60))
def test_dry_index_equals_dry_penalties_on_random_and_repetitive_sequences(seed):
    rng = np.random.default_rng(seed)
    if seed % 2:
        period = [int(x) for x in rng.integers(0, 6, size=int(rng.integers(1, 9)))]
        seq = (period * 40)[: int(rng.integers(5, 200))]
        # a few noise tokens break the loop
        for at in rng.integers(0, len(seq), size=3):
            seq[int(at)] = int(rng.integers(0, 6))
    else:
        seq = rng.integers(
            0, int(rng.choice([3, 8, 30])), size=int(rng.integers(2, 150))
        ).tolist()
    allowed = int(rng.integers(0, 6))
    base = float(rng.choice([0.5, 1.0, 1.75, 4.0]))
    mult = float(rng.choice([0.8, 1.0]))
    brk = rng.choice(8, size=int(rng.integers(0, 3)), replace=False).tolist()
    last_n = int(rng.choice([-1, 7, 33, 500]))
    idx = sm.DryIndex()
    done = 0
    while done < len(seq):
        step = 1 if done else int(rng.integers(1, len(seq) + 1))
        idx.extend(seq[done : done + step])
        done += step
        want = sm.dry_penalties(seq[:done], mult, base, allowed, brk, last_n=last_n)
        assert idx.penalties(mult, base, allowed, brk, last_n=last_n) == want


class _CountingList(list):
    reads = 0

    def __getitem__(self, i):
        type(self).reads += 1
        return super().__getitem__(i)


def _dry_reads_per_step(n: int) -> int:
    """Element reads of one ``penalties`` call at context length n: the last token (0) occurs at every other
    position but no 2-gram ending in it repeats, so there is no match to penalize."""
    ids = []
    for k in range(n // 2):
        ids += [1000 + k, 0]
    idx = sm.DryIndex()
    idx.extend(ids)
    idx.penalties(0.8, 1.75, 2)  # first call builds the index
    idx.ids = _CountingList(idx.ids)
    _CountingList.reads = 0
    assert idx.penalties(0.8, 1.75, 2) == {}
    return _CountingList.reads


def test_dry_step_cost_does_not_grow_with_the_occurrences_of_the_last_token():
    reads = [_dry_reads_per_step(n) for n in (400, 1600, 6400)]
    assert reads[2] <= reads[0] + 8, reads
