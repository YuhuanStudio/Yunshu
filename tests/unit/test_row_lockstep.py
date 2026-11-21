"""Rows in lockstep share one dense projection call; each row's result equals the one-row call, and rows that diverge neither deadlock nor mix."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("greenlet")

from yunshu_engine.kernels import row_lockstep, window_rows  # noqa: E402


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    window_rows.install()
    calls: list[int] = []

    def fake(w, x):  # the GPU kernel is stood in for by the stock matmul per row (CPU)
        calls.append(int(x.shape[0]))
        return mx.concatenate([x[i : i + 1] @ w.T for i in range(x.shape[0])], axis=0)

    monkeypatch.setattr(row_lockstep, "rows_matmul", fake)
    for k in row_lockstep.STATS:
        row_lockstep.STATS[k] = 0
    yield calls
    window_rows.uninstall()


def _lin(n=8, k=128):
    lin = nn.Linear(k, n, bias=False)
    lin.weight = lin.weight.astype(mx.bfloat16)
    return lin


def test_rows_park_and_share_one_call(_installed):
    lin = _lin()
    xs = [mx.random.normal((1, 1, 128)).astype(mx.bfloat16) for _ in range(3)]
    ref = [lin(x) for x in xs]
    out = row_lockstep.run_rows([lambda x=x: lin(x) for x in xs])
    assert _installed == [3]  # one shared call for three rows
    for a, b in zip(out, ref, strict=True):
        assert a.shape == b.shape and bool(mx.array_equal(a, b))
    assert row_lockstep.STATS["rows_shared"] == 3


def test_a_row_alone_takes_the_stock_path(_installed):
    lin = _lin()
    x = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
    (out,) = row_lockstep.run_rows([lambda: lin(x)]) or [None]
    assert _installed == [] and bool(mx.array_equal(out, lin(x)))


def test_diverging_rows_do_not_deadlock_or_mix(_installed):
    a, b = _lin(), _lin()
    x = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
    # row 0 calls a then b; row 1 calls b only: they meet at b
    out = row_lockstep.run_rows([lambda: a(x), lambda: b(x)])
    assert len(out) == 2 and bool(mx.array_equal(out[1], b(x)))


def test_an_error_in_a_row_propagates_and_clears_the_run(_installed):
    lin = _lin()
    x = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)

    def boom():
        lin(x)
        raise RuntimeError("row failed")

    with pytest.raises(RuntimeError, match="row failed"):
        row_lockstep.run_rows([boom, lambda: lin(x)])
    assert row_lockstep._RUN is None


def test_the_round_driver_flag_time_rows_alone_does_not_block_lockstep():
    from types import SimpleNamespace

    from yunshu_engine.round_driver.generic import GenericBatch

    b = object.__new__(GenericBatch)
    b.lm = SimpleNamespace()
    b.hiddens = []
    b.time_rows = (
        True  # the driver sets it for every multi-row round of a family with ngram caps
    )
    b.rows = [
        SimpleNamespace(ngram=None, req=None),
        SimpleNamespace(ngram=None, req=None),
    ]
    assert b._lockstep_ok([1, 1], False)
    b.rows[0].ngram = object()  # a drafter row is timed on its own: per-row path
    assert not b._lockstep_ok([1, 1], False)
