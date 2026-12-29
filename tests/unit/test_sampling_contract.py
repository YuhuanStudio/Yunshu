"""Sampling contract: top_p / top_k edge cases and path-independent seeded draws."""

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine import keyed_sampling
from yunshu_engine.batch_runner import RowParams
from yunshu_engine.keyed_sampling import KeyedSampler, filter_logprobs


def _params(**kw):
    base = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0)
    base.update(kw)
    return RowParams(**base)


def _lp(logits, dtype=mx.float32):
    x = mx.array(logits, dtype=mx.float32)
    return (x - mx.logsumexp(x, axis=-1, keepdims=True)).astype(dtype)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("top_p", [0.0, 1e-10, 1e-6, 0.5, 0.95, 1.0])
def test_top_p_always_keeps_a_finite_candidate(top_p, dtype):
    lp = _lp([[0.7, 0.2, 0.1], [1.0, 1.0, 1.0]], dtype)
    out = np.array(filter_logprobs(lp.astype(mx.float32), _params(top_p=top_p)))
    assert np.isfinite(out).any(axis=-1).all()
    assert np.isfinite(out[0, 0])  # the most probable token survives


def test_top_p_tiny_keeps_only_the_top_token():
    lp = _lp([[0.1, 3.0, 0.5, 0.2]])
    out = np.array(filter_logprobs(lp, _params(top_p=1e-10)))
    assert np.isfinite(out).tolist() == [[False, True, False, False]]


def test_top_p_unnormalized_logprobs():
    lp = _lp([[0.1, 3.0, 0.5, 0.2]]) - 5.0  # sums to far less than 1
    out = np.array(filter_logprobs(lp, _params(top_p=0.5)))
    assert np.isfinite(out[0, 1]) and np.isfinite(out).sum() >= 1


def test_top_p_statistics_match_nucleus():
    logits = [0.0, 1.0, 2.0, 3.0, 4.0]
    p = np.exp(np.array(_lp(logits)))
    order = np.argsort(-p)
    keep = set(order[: int(np.searchsorted(np.cumsum(p[order]), 0.8)) + 1].tolist())
    n = 4000
    s = KeyedSampler(_params(top_p=0.8), seed=3)
    tok = np.array(s.sample_positions(mx.broadcast_to(_lp(logits), (n, 5)), range(n)))
    assert set(tok.tolist()) == keep


@pytest.mark.parametrize("k", [0, 1, 31, 32, 33, 10**9])
def test_top_k_at_or_above_vocab_is_a_noop(k):
    lp = _lp(np.linspace(0, 3, 32)[None])
    out = np.array(filter_logprobs(lp, _params(top_k=k)))
    assert np.isfinite(out).sum() == (1 if k == 1 else min(k, 32) if k else 32)


def test_xtc_stays_on_the_stateful_sampler():
    assert not keyed_sampling.supports(RowParams(1.0, 1.0, 0, 0.0, 1, 0.5, 0.1))


# ── R23: one per-choice seed derivation for every route ──────────────────────────────
import pathlib  # noqa: E402

from yunshu_gateway.routers._chat_shared import per_choice_seed  # noqa: E402

_ROUTERS = pathlib.Path(__file__).resolve().parents[2] / "python/yunshu_gateway/routers"


_MASK64 = 0xFFFFFFFFFFFFFFFF


@pytest.mark.parametrize("seed", [0, 7, -1, -(2**63), 2**63 - 1, 2**200])
def test_choice_zero_keeps_the_callers_seed(seed):
    # n=1 and choice 0 of an n>1 request must draw the same stream, and both carry the seed
    # reduced to the 64 bits the sampler keys on.
    assert per_choice_seed(seed, 0) == seed & _MASK64


@pytest.mark.parametrize("seed", [0, -1, 2**63 - 2, 2**63 - 1, 2**200])
def test_choice_seeds_are_one_64bit_value_each_and_distinct(seed):
    seeds = [per_choice_seed(seed, i) for i in range(8)]
    assert len(set(seeds)) == 8
    assert all(0 <= s <= _MASK64 for s in seeds)


def test_every_route_derives_choice_seeds_through_the_shared_helper():
    for name in ("chat.py", "completions.py", "responses.py"):
        src = (_ROUTERS / name).read_text()
        assert "req.seed +" not in src, name


def _driver_row(params, seed, generated=0):
    from yunshu_engine.round_driver import driver as drv

    req = drv.Request([1, 2, 3], 8, sampling=params)
    row = drv._Row(req=req, cache=None, mtp_cache=None, generated=generated)
    if keyed_sampling.supports(params):
        row.base = keyed_sampling.seed_base(seed)
    return drv, row


def test_round_driver_sample_matches_the_keyed_stream():
    params = _params(top_p=0.9, top_k=20, temperature=0.8)
    rng = np.random.default_rng(3)
    steps = [_lp(rng.normal(size=(1, 64)).astype(np.float32)) for _ in range(8)]
    drv, row = _driver_row(params, 7)
    d = object.__new__(drv.RoundDriver)
    got = []
    for lp in steps:
        got.append(int(d._sample(row, lp)[0]))
        row.generated += 1
    keyed = KeyedSampler(params, seed=7)
    assert got == [int(keyed.sample_positions(x, [i])[0]) for i, x in enumerate(steps)]


@pytest.mark.parametrize("top_p,top_k", [(1e-10, 0), (1.0, 10**9), (0.0, 33)])
def test_round_driver_sample_survives_edge_filters(top_p, top_k):
    lp = _lp(np.linspace(0, 3, 32)[None])
    for params in (
        _params(top_p=top_p, top_k=top_k),
        _params(top_p=top_p, top_k=top_k, min_p=0.0),
    ):
        drv, row = _driver_row(params, 1)
        d = object.__new__(drv.RoundDriver)
        assert 0 <= int(d._sample(row, lp)[0]) < 32
        row.base = None  # stateful path (XTC-style) takes the same filters
        assert 0 <= int(d._sample(row, lp)[0]) < 32


def test_one_logical_request_cancels_every_choice():
    """n>1 choices share the one tracker entry (and cancel event) of their request id."""
    from yunshu_engine.request_tracker import RequestTracker

    t = RequestTracker()
    gen = t.register("cmpl-1", "m")
    choices = [gen.cancel_event for _ in range(3)]  # what every choice is handed
    assert t.cancel("cmpl-1")
    assert all(ev.is_set() for ev in choices)
