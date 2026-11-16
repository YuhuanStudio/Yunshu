"""window_ssm: a decode window through a Mamba2-style mixer and a routing gate equals the one-token calls bit for bit, and its cache transaction commits any accepted length."""

import sys
from pathlib import Path

import mlx.core as mx
import pytest

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
pytest.importorskip("mlx_vlm.models.nemotron_h.language")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import gspec_tiny  # noqa: E402

from yunshu_engine.kernels import window_rows, window_ssm  # noqa: E402

PROMPT = list(range(5, 90))
WINDOW = [11, 22, 33, 44]


@pytest.fixture(scope="module")
def lm():
    return gspec_tiny.build("nemotron_h")[0]


@pytest.fixture()
def fixed(lm):
    window_rows.install()
    window_rows.mark(lm)
    assert (
        window_ssm.mark(lm) == 6
    )  # three mixers and three routing gates in the tiny pattern
    yield lm
    window_ssm.uninstall()
    window_rows.uninstall()


def _prefilled(lm):
    cache = lm.make_cache()
    mx.eval(lm(mx.array([PROMPT]), cache=cache).logits)
    return cache


def _window(lm, cache, tokens):
    with window_rows.window():
        out = lm(mx.array([tokens]), cache=cache).logits[0]
    mx.eval(out)
    return out


def _one_token(lm, cache, tokens):
    rows = [lm(mx.array([[t]]), cache=cache).logits[0, 0] for t in tokens]
    out = mx.stack(rows) if rows else mx.zeros((0,))
    mx.eval(out)
    return out


def _state(cache):
    out = []
    for c in cache:
        if hasattr(c, "keys"):
            out += [c.keys[..., : c.offset, :], c.values[..., : c.offset, :]]
        else:
            out += [c[0], c[1]]
    mx.eval(out)
    return out


def test_control_stock_window_is_not_the_one_token_call(lm):
    window_rows.install()
    try:
        window_rows.mark(lm)
        got = _window(lm, _prefilled(lm), WINDOW)
        want = _one_token(lm, _prefilled(lm), WINDOW)
        assert not mx.array_equal(got, want), (
            "stock window already bitwise equal on this build"
        )
    finally:
        window_rows.uninstall()


def test_stock_window_transaction_refuses_to_commit(lm):
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    cache = _prefilled(lm)
    txn = start_speculative_cache(cache, len(WINDOW))
    _window(lm, cache, WINDOW)
    with pytest.raises(RuntimeError, match="temporal records"):
        txn.commit([2])
    txn.abort()


@pytest.mark.parametrize("k", [2, 3, 4])
def test_window_logits_equal_one_token_calls(fixed, k):
    got = _window(fixed, _prefilled(fixed), WINDOW[:k])
    want = _one_token(fixed, _prefilled(fixed), WINDOW[:k])
    assert mx.array_equal(got, want)


@pytest.mark.parametrize("kept", [0, 1, 2, 3, 4])
def test_transaction_commits_any_accepted_length(fixed, kept):
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    cache = _prefilled(fixed)
    txn = start_speculative_cache(cache, len(WINDOW))
    _window(fixed, cache, WINDOW)
    txn.commit([kept])
    ref = _prefilled(fixed)
    _one_token(fixed, ref, WINDOW[:kept])
    for a, b in zip(_state(cache), _state(ref), strict=True):
        assert mx.array_equal(a, b)
    nxt = [77]
    assert mx.array_equal(_one_token(fixed, cache, nxt), _one_token(fixed, ref, nxt))


def test_abort_restores_the_cache(fixed):
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    cache = _prefilled(fixed)
    before = _state(cache)
    txn = start_speculative_cache(cache, len(WINDOW))
    _window(fixed, cache, WINDOW)
    txn.abort()
    for a, b in zip(_state(cache), before, strict=True):
        assert mx.array_equal(a, b)


def test_one_token_and_prefill_calls_are_stock(fixed):
    # a one-position call inside the scope and a multi-position call outside it take the stock mixer
    cache = _prefilled(fixed)
    ref = _prefilled(fixed)
    with window_rows.window():
        a = fixed(mx.array([[WINDOW[0]]]), cache=cache).logits
    b = fixed(mx.array([[WINDOW[0]]]), cache=ref).logits
    assert mx.array_equal(a, b)
    assert mx.array_equal(_state(cache)[1], _state(ref)[1])


def test_routing_gate_window_equals_per_row_calls(fixed):
    # passes on this build before the wrapper too (stock GEMM == GEMV here); the per-row wrapper pins it where it is not
    gate = fixed.backbone.layers[2].mixer.gate
    x = mx.random.normal((1, 4, gate.weight.shape[1])).astype(mx.bfloat16)
    with window_rows.window():
        inds, scores = gate(x)
    rows = [gate(x[:, i : i + 1]) for i in range(4)]
    assert mx.array_equal(inds, mx.concatenate([r[0] for r in rows], axis=1))
    assert mx.array_equal(scores, mx.concatenate([r[1] for r in rows], axis=1))
