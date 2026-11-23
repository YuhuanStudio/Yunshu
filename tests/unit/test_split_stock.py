"""split_stock: every prefill row gets the bits of the full-chunk call, whatever span it was in."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine.kernels import gdn_prefill, split_stock


@pytest.fixture(autouse=True)
def _generic_split_engaged(monkeypatch):
    """The generic layer enters the prefill scope only after its split install enabled split mode."""
    monkeypatch.setattr(gdn_prefill, "split_enabled", lambda: True)


THRESHOLD = 100  # the fake kernel is "different" below this many rows, like a stock kernel choice by M


@pytest.fixture
def m_dependent(monkeypatch):
    """nn.Linear's stock call, made row-count dependent below THRESHOLD rows (an arithmetic change of 1 ulp-ish)."""
    stock = nn.Linear.__call__

    def call(self, x):
        y = stock(self, x)
        rows = 1
        for d in x.shape[:-1]:
            rows *= int(d)
        return y * (1.0 + 2**-7) if rows < THRESHOLD else y

    monkeypatch.setattr(nn.Linear, "__call__", call)
    monkeypatch.setitem(
        split_stock.NAX_DENSE, "on", False
    )  # the floor path, whatever device runs the test
    split_stock.FLOORS.clear()
    for key in split_stock.CALLS:
        split_stock.CALLS[key] = 0
    yield
    split_stock.FLOORS.clear()


def _model():
    mx.random.seed(3)
    lin = nn.Linear(64, 32, bias=False)
    lin.weight = lin.weight.astype(mx.bfloat16)
    return lin


def test_floor_is_found_by_calibration(m_dependent):
    lin = _model()
    info = split_stock.install([("proj", lin)])
    assert info["modules"] == 1 and info["no_floor"] == []
    (floor,) = set(split_stock.FLOORS.values())
    assert floor == THRESHOLD


def test_a_row_has_the_same_bits_in_every_span(m_dependent):
    lin = _model()
    split_stock.install([("proj", lin)])
    x = (mx.random.normal((300, 64)) * 0.5).astype(mx.bfloat16)
    with gdn_prefill.prefill_scope():
        whole = lin(x[None])[0]
        parts = mx.concatenate(
            [lin(x[a:b][None])[0] for a, b in ((0, 64), (64, 130), (130, 300))]
        )
    mx.eval(whole, parts)
    assert bool(mx.array_equal(whole, parts))
    assert split_stock.CALLS["padded"] > 0


def test_outside_a_prefill_scope_the_call_is_the_stock_one(m_dependent):
    lin = _model()
    split_stock.install([("proj", lin)])
    x = (mx.random.normal((5, 64)) * 0.5).astype(mx.bfloat16)
    y = lin(x[None])
    ref = split_stock.nn.Linear.__call__(lin, x[None])
    assert bool(mx.array_equal(y, ref))
    assert sum(split_stock.CALLS.values()) == 0


def test_rows_above_the_chunk_run_in_blocks(m_dependent):
    lin = _model()
    split_stock.install([("proj", lin)])
    x = (mx.random.normal((600, 64)) * 0.5).astype(mx.bfloat16)
    floor = next(iter(split_stock.FLOORS.values()))
    with gdn_prefill.prefill_scope():
        got = split_stock.run_rows(lambda r: nn.Linear.__call__(lin, r), x, floor, 256)
    assert (
        split_stock.CALLS["blocked"] >= 1 and split_stock.CALLS["padded"] >= 1
    )  # 600 = 256 + 256 + 88 (< floor)
    assert bool(mx.array_equal(got, nn.Linear.__call__(lin, x)))


def test_the_head_is_not_swapped(m_dependent):
    head, proj = _model(), _model()
    info = split_stock.install(
        [("language_model.lm_head", head), ("layers.0.q_proj", proj)]
    )
    assert info["modules"] == 1 and type(head) is nn.Linear


def test_a_non_repeatable_kernel_has_no_floor_and_is_reported(monkeypatch):
    stock = nn.Linear.__call__
    calls = [0]

    def call(self, x):
        calls[0] += 1
        return stock(self, x) * (1.0 + 2**-7 * (calls[0] % 2))

    monkeypatch.setattr(nn.Linear, "__call__", call)
    split_stock.FLOORS.clear()
    info = split_stock.install([("proj", _model())])
    assert len(info["no_floor"]) == 1
    split_stock.FLOORS.clear()


def test_a_tail_below_the_minimum_rows_stays_on_the_stock_call(m_dependent):
    lin = _model()
    split_stock.install([("proj", lin)])
    x = (mx.random.normal((10, 64)) * 0.5).astype(mx.bfloat16)
    with gdn_prefill.prefill_scope():
        y = lin(x[None])
    assert bool(mx.array_equal(y, nn.Linear.__call__(lin, x[None])))
    assert sum(split_stock.CALLS.values()) == 0


def test_dense_bf16_runs_the_fixed_tile_without_padding(m_dependent, monkeypatch):
    """Where the device has NAX a dense bf16 projection uses the one-tile kernel at any row count: no floor, no pad."""
    from yunshu_engine.kernels import nax_dense

    monkeypatch.setattr(nax_dense, "usable", lambda: True)
    seen = []

    def fake(x, w):
        seen.append(int(x.shape[0]))
        return mx.matmul(x, w.T)

    monkeypatch.setattr(nax_dense, "matmul", fake)
    monkeypatch.setitem(split_stock.NAX_DENSE, "on", True)
    lin = _model()
    info = split_stock.install([("proj", lin)])
    assert (
        info["no_floor"] == [] and not split_stock.FLOORS
    )  # no calibration for a NAX layout
    x = (mx.random.normal((300, 64)) * 0.5).astype(mx.bfloat16)
    with gdn_prefill.prefill_scope():
        whole = lin(x[None])[0]
        parts = mx.concatenate([lin(x[a:b][None])[0] for a, b in ((0, 64), (64, 300))])
    mx.eval(whole, parts)
    assert bool(mx.array_equal(whole, parts))
    assert split_stock.CALLS["nax_dense"] == 3 and split_stock.CALLS["padded"] == 0
    assert seen == [300, 64, 236]


def test_a_nax_dense_launch_failure_falls_back_to_the_floors(m_dependent, monkeypatch):
    from yunshu_engine.kernels import nax_dense

    monkeypatch.setattr(nax_dense, "usable", lambda: True)

    def boom(x, w):
        raise RuntimeError("metal compile failed")

    monkeypatch.setattr(nax_dense, "matmul", boom)
    monkeypatch.setitem(split_stock.NAX_DENSE, "on", True)
    lin = _model()
    split_stock.install([("proj", lin)])
    x = (mx.random.normal((80, 64)) * 0.5).astype(mx.bfloat16)
    with gdn_prefill.prefill_scope():
        y = lin(x[None])[0]
    mx.eval(y)
    assert split_stock.NAX_DENSE["on"] is False and split_stock.CALLS["padded"] == 0
    with gdn_prefill.prefill_scope():
        y2 = lin(x[None])[0]  # the second call is the floor path
    mx.eval(y2)
    assert split_stock.CALLS["padded"] == 1
