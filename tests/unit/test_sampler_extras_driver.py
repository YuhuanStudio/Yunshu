"""typical-p, DRY and mirostat v2 on the round driver (generic layer, CPU tiny model): the mlx filters equal the
numpy reference, each sampler changes the reply the way it promises, a row's reply does not depend on its
neighbours, and defaults off leave every reply as it was."""

from __future__ import annotations

import numpy as np
import pytest

from tests.support.round_driver_generic_support import (  # noqa: F401,F811
    TinyLM,
    cpu_and_clear_log,
    make,
    mx,
    prompt,
    request,
    run,
    tokens,
)
from yunshu_engine import keyed_sampling, sampler_math
from yunshu_engine.batch_runner import RowParams
from yunshu_engine.sampler_extras import DryProcessor

N = 40


def _row(**kw):
    return RowParams(1.0, 1.0, 0, 0.0, kw.pop("seed", 7), **kw)


def _solo_and_together(specs):
    """``specs``: ``[(prompt ids, request kwargs)]``; each row's tokens alone and with all rows in one driver."""
    lm = TinyLM(3)

    def reqs(items):
        return [request(lm, ids, N, handle=i, **kw) for i, (ids, kw) in items]

    solo = []
    for i, (ids, kw) in enumerate(specs):
        out = run(make(lm), reqs([(i, (ids, kw))]))
        solo.append(tokens(out, i))
    together = run(make(lm), reqs(list(enumerate(specs))))
    return solo, [tokens(together, i) for i in range(len(specs))]


# ── the mlx filters against the reference ───────────────────────────────────


@pytest.mark.parametrize("p", [0.2, 0.6, 0.95])
def test_typical_filter_keeps_what_the_reference_keeps(p):
    rng = np.random.default_rng(1)
    rows = rng.normal(size=(8, 300)) * rng.uniform(0.5, 4.0, size=(8, 1))
    logits = mx.array(rows.astype(np.float32))
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    kept = np.isfinite(np.array(keyed_sampling.typical_filter(lp, p)))
    ref = np.stack([sampler_math.typical_keep(np.array(r), p) for r in lp])
    assert (kept == ref).all()


def test_typical_filter_ignores_removed_tokens_and_a_shifted_row():
    row = mx.array([[2.0, 1.0, -np.inf, 0.5, -np.inf, 0.1]])
    shifted = row - 7.0  # rows need not be normalized
    a = np.isfinite(np.array(keyed_sampling.typical_filter(row, 0.5)))
    b = np.isfinite(np.array(keyed_sampling.typical_filter(shifted, 0.5)))
    assert (a == b).all()
    assert not a[0, 2] and not a[0, 4]


def test_filter_logprobs_applies_typical_first_and_off_is_a_noop():
    lp = mx.array(np.log(np.array([[0.3] + [0.1] * 7], dtype=np.float32)))
    on = np.array(
        keyed_sampling.filter_logprobs(
            lp, RowParams(1.0, 1.0, 0, 0.0, 1, typical_p=0.25)
        )
    )
    assert not np.isfinite(on[0, 0]) and np.isfinite(on[0, 1:]).sum() == 3
    off = np.array(keyed_sampling.filter_logprobs(lp, RowParams(1.0, 1.0, 0, 0.0, 1)))
    assert np.array_equal(off, np.array(lp))


def test_typical_p_disables_the_candidate_shortcut_and_mirostat_leaves_the_keyed_sampler():
    logits = mx.array(
        np.concatenate([[12.0, 11.0, 10.0], np.zeros(4093)])[None].astype(np.float32)
    )
    big = logits - mx.logsumexp(
        logits, axis=-1, keepdims=True
    )  # a peaked row: the top-p mass sits in the candidates
    plain = RowParams(1.0, 0.9, 0, 0.0, 1)
    typical = RowParams(1.0, 0.9, 0, 0.0, 1, typical_p=0.5)
    assert keyed_sampling.candidate_rows(big, plain) is not None
    assert keyed_sampling.candidate_rows(big, typical) is None
    assert keyed_sampling.supports(typical)
    assert not keyed_sampling.supports(RowParams(1.0, 1.0, 0, 0.0, 1, mirostat=2))


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_dry_processor_subtracts_the_reference_penalties(dtype):
    ctx = [1, 2, 3, 4, 1, 2, 3]
    proc = DryProcessor(0.8, 1.75, 2, breakers=[])
    logits = mx.array(np.linspace(-1, 1, 10, dtype=np.float32)[None]).astype(dtype)
    out = proc(mx.array(ctx), logits)
    expect = np.array(logits.astype(mx.float32))
    for t, v in sampler_math.dry_penalties(ctx, 0.8, 1.75, 2).items():
        expect[0, t] -= np.float32(v)
    assert np.allclose(
        np.array(out.astype(mx.float32)),
        expect,
        atol=2e-2 if dtype == mx.bfloat16 else 1e-6,
    )
    assert proc(mx.array([5]), logits) is logits  # nothing to match


# ── on the driver ──────────────────────────────────────────────────────────


def test_defaults_off_leave_a_sampled_reply_unchanged():
    lm = TinyLM(3)
    ids = prompt(20)
    base = tokens(run(make(lm), [request(lm, ids, N, handle=0, sampling=_row())]), 0)
    explicit = tokens(
        run(
            make(lm),
            [request(lm, ids, N, handle=0, sampling=_row(typical_p=1.0, mirostat=0))],
        ),
        0,
    )
    assert base == explicit


def test_typical_p_changes_the_stream_and_is_seeded():
    lm = TinyLM(3)
    ids = prompt(20)

    def go(**kw):
        return tokens(
            run(make(lm), [request(lm, ids, N, handle=0, sampling=_row(**kw))]), 0
        )

    off = go()
    assert go(typical_p=0.05) != off
    assert go(typical_p=0.05) == go(typical_p=0.05)
    assert go(typical_p=0.05, seed=8) != go(typical_p=0.05, seed=7)


def test_dry_forbids_repeating_a_trigram_a_plain_row_repeats():
    lm = TinyLM(3)
    ids = prompt(20)

    def repeats(toks):
        ctx = list(ids) + toks
        return [
            j
            for j in range(len(ids), len(ctx))
            if any(ctx[i - 2 : i + 1] == ctx[j - 2 : j + 1] for i in range(2, j))
        ]

    plain = tokens(run(make(lm), [request(lm, ids, N, handle=0)]), 0)
    assert repeats(plain), (
        "the tiny model should loop without DRY (the test would prove nothing)"
    )
    dry = tokens(
        run(
            make(lm),
            [
                request(
                    lm, ids, N, handle=0, processors=[DryProcessor(1000.0, 1.75, 2, [])]
                )
            ],
        ),
        0,
    )
    assert dry != plain
    assert not repeats(dry)


def test_mirostat_with_a_tiny_target_is_greedy_and_otherwise_seeded():
    lm = TinyLM(3)
    ids = prompt(20)

    def go(**kw):
        return tokens(
            run(make(lm), [request(lm, ids, N, handle=0, sampling=_row(**kw))]), 0
        )

    greedy = tokens(run(make(lm), [request(lm, ids, N, handle=0)]), 0)
    # mu = 2 * tau = 0.02 bits and no learning: only the most likely token survives the surprise cut
    assert go(mirostat=2, mirostat_tau=0.01, mirostat_eta=0.0) == greedy
    a = go(mirostat=2, mirostat_tau=5.0, mirostat_eta=0.1)
    assert a == go(mirostat=2, mirostat_tau=5.0, mirostat_eta=0.1)
    assert a != go(mirostat=2, mirostat_tau=5.0, mirostat_eta=0.1, seed=99)
    assert a != go()  # a different sampler than the plain draw


def test_rows_with_different_samplers_each_equal_their_solo_run():
    specs = [
        (prompt(20), {"sampling": _row(typical_p=0.3, seed=1)}),
        (prompt(33, 2), {"sampling": _row(mirostat=2, mirostat_tau=3.0, seed=2)}),
        (prompt(12, 3), {"processors": [DryProcessor(50.0, 1.75, 2, [])]}),
        (prompt(27, 4), {"sampling": _row(seed=4)}),
        (
            prompt(17, 5),
            {
                "sampling": _row(typical_p=0.5, seed=5),
                "processors": [DryProcessor(5.0, 2.0, 3, [])],
            },
        ),
    ]
    solo, together = _solo_and_together(specs)
    assert together == solo
    assert len({tuple(s) for s in solo}) == len(specs)  # the rows really differ


# ── llama.cpp chain order and the incremental DRY index ───────────────────


def _llama_chain_keep(lp, top_k, typical_p, top_p, min_p):
    """llama.cpp's chain on one row (numpy): top_k -> typ_p -> top_p -> min_p; the kept mask."""
    keep = np.isfinite(lp)
    if 0 < top_k < lp.size:
        keep &= lp >= np.sort(lp)[-top_k]
    row = np.where(keep, lp, -np.inf)
    if typical_p < 1.0:
        keep &= sampler_math.typical_keep(row, typical_p)
        row = np.where(keep, lp, -np.inf)
    if top_p < 1.0:
        p = np.exp(row - np.max(row))
        p /= p.sum()
        order = np.argsort(-p, kind="stable")
        before = np.cumsum(p[order]) - p[order]
        k = np.zeros(lp.size, dtype=bool)
        k[order] = (before < top_p) | (np.arange(lp.size) == 0)
        keep &= k
        row = np.where(keep, lp, -np.inf)
    if min_p:
        p = np.exp(row - np.max(row))
        p /= p.sum()
        keep &= p >= min_p * p.max()
    return keep


@pytest.mark.parametrize("seed", range(12))
def test_filter_chain_with_typical_matches_the_llama_cpp_order(seed):
    rng = np.random.default_rng(seed)
    lp = rng.normal(size=(1, 64)).astype(np.float32) * 2
    lp = lp - np.log(np.exp(lp).sum())
    top_k = int(rng.choice([3, 5, 12, 30]))
    typical_p = float(rng.choice([0.3, 0.6, 0.9]))
    top_p = float(rng.choice([1.0, 0.8]))
    min_p = float(rng.choice([0.0, 0.05]))
    params = RowParams(1.0, top_p, top_k, min_p, 1, typical_p=typical_p)
    got = np.isfinite(np.array(keyed_sampling.filter_logprobs(mx.array(lp), params)))[0]
    assert (got == _llama_chain_keep(lp[0], top_k, typical_p, top_p, min_p)).all()


def test_top_k_changes_which_tokens_typical_keeps():
    lp = np.log(np.array([[0.4, 0.2, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05]], np.float32))
    both = np.isfinite(
        np.array(
            keyed_sampling.filter_logprobs(
                mx.array(lp), RowParams(1.0, 1.0, 2, 0.0, 1, typical_p=0.9)
            )
        )
    )
    typical_first = np.isfinite(
        np.array(keyed_sampling.typical_filter(mx.array(lp), 0.9))
    )
    assert both.sum() <= 2 and not (both == typical_first).all()


def test_defaults_off_filter_order_is_unchanged_without_typical():
    lp = mx.array(
        np.log(np.array([[0.4, 0.2, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05]], np.float32))
    )
    out = np.array(keyed_sampling.filter_logprobs(lp, RowParams(0.5, 0.7, 3, 0.02, 1)))
    from mlx_lm.sample_utils import apply_min_p

    ref = (
        np.array(
            keyed_sampling.top_k_filter(
                apply_min_p(keyed_sampling.top_p_filter(lp, 0.7), 0.02), 3
            )
        )
        * 2.0
    )
    assert np.array_equal(out, ref)


@pytest.mark.parametrize("seed", range(40))
def test_dry_index_equals_the_full_scan_at_every_step(seed):
    rng = np.random.default_rng(seed)
    vocab = int(rng.choice([3, 6, 20]))
    seq = rng.integers(0, vocab, size=int(rng.integers(2, 120))).tolist()
    mult = float(rng.choice([0.0, 0.8, 1.0]))
    base = float(rng.choice([0.5, 1.0, 1.75, 4.0]))
    allowed = int(rng.integers(1, 5))
    brk = rng.choice(vocab, size=int(rng.integers(0, 3)), replace=False).tolist()
    last_n = int(rng.choice([-1, 5, 17, 200]))
    idx = sampler_math.DryIndex()
    done = 0
    while done < len(seq):  # grow by uneven steps, like prompt then one token at a time
        step = 1 if done else int(rng.integers(1, len(seq) + 1))
        idx.extend(seq[done : done + step])
        done += step
        want = sampler_math.dry_penalties(
            seq[:done], mult, base, allowed, brk, last_n=last_n
        )
        got = idx.penalties(mult, base, allowed, brk, last_n=last_n)
        # the dict order has no effect: the processor subtracts at unique ids
        assert got == want


def test_dry_processor_grows_its_index_and_reindexes_a_new_context():
    proc = DryProcessor(0.8, 1.75, 2, breakers=[])
    logits = mx.array(np.zeros((1, 10), np.float32))
    a = [1, 2, 3, 4, 1, 2, 3]
    for n in range(2, len(a) + 1):
        out = proc(mx.array(a[:n]), logits)
        expect = np.zeros(10, np.float32)
        for t, v in sampler_math.dry_penalties(a[:n], 0.8, 1.75, 2).items():
            expect[t] -= np.float32(v)
        assert np.allclose(np.array(out)[0], expect)
    b = [9, 8, 9, 8, 9]  # not an extension: the index starts over
    out = proc(mx.array(b), logits)
    expect = np.zeros(10, np.float32)
    for t, v in sampler_math.dry_penalties(b, 0.8, 1.75, 2).items():
        expect[t] -= np.float32(v)
    assert np.allclose(np.array(out)[0], expect)
