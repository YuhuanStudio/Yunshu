"""NaxRawLinear routing: the fixed-tile NAX matmul only inside split-invariant prefill math, stock everywhere else."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

from yunshu_engine.kernels import gdn_prefill, nax_prefill, nax_raw  # noqa: E402


@pytest.fixture(autouse=True)
def _restore():
    saved = dict(gdn_prefill._STATE)
    yield
    gdn_prefill._STATE.clear()
    gdn_prefill._STATE.update(saved)


def _layer(n=64, k=128, bits=8, group=64, bias=False):
    lin = nn.QuantizedLinear(k, n, bias=bias, group_size=group, bits=bits)
    lin.__class__ = nax_raw.NaxRawLinear
    return lin


def _spy(monkeypatch):
    calls = {"nax": [], "stock": []}

    def fake_matmul(x, w, s, b, *, bits, group):
        calls["nax"].append((tuple(x.shape), bits, group))
        return mx.zeros((x.shape[0], s.shape[0]), dtype=mx.bfloat16)

    def fake_stock(self, x):
        calls["stock"].append(tuple(x.shape))
        return mx.zeros((*x.shape[:-1], self.scales.shape[0]), dtype=x.dtype)

    monkeypatch.setattr(nax_raw, "matmul", fake_matmul)
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", fake_stock)
    monkeypatch.setattr(nax_prefill, "enabled", lambda: True)
    return calls


def _split(on: bool, prefill: bool, tail: bool = False):
    gdn_prefill._STATE.update(enabled=True, split=on)
    return (
        gdn_prefill.prefill_scope()
        if prefill
        else (gdn_prefill.tail_scope() if tail else _Null())
    )


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_a_body_span_runs_the_fixed_tile_matmul(monkeypatch) -> None:
    calls = _spy(monkeypatch)
    layer = _layer()
    x = mx.zeros((1, 100, 128), dtype=mx.bfloat16)
    with _split(True, True):
        y = layer(x)
    assert calls["nax"] == [((100, 128), 8, 64)] and calls["stock"] == []
    assert y.shape == (1, 100, 64) and y.dtype == mx.bfloat16


def test_decode_and_tail_and_unsplit_calls_are_the_stock_call(monkeypatch) -> None:
    calls = _spy(monkeypatch)
    layer = _layer()
    x = mx.zeros((1, 3, 128), dtype=mx.bfloat16)
    with _split(True, False):  # decode: no prefill scope
        layer(x)
    with _split(True, False, tail=True):  # the prompt tail
        layer(x)
    with _split(False, True):  # split mode not engaged
        layer(x)
    assert calls["nax"] == [] and calls["stock"] == [(1, 3, 128)] * 3


def test_a_narrow_output_runs_stock_in_fixed_blocks(monkeypatch) -> None:
    calls = _spy(monkeypatch)
    layer = _layer(n=8)  # below one fragment: not eligible
    with _split(True, True):
        layer(mx.zeros((1, 150, 128), dtype=mx.bfloat16))
    assert calls["nax"] == []
    assert [s[0] for s in calls["stock"]] == [
        64,
        64,
        22,
    ]  # 64-row blocks, the same at any run length


def test_the_input_dtype_is_kept(monkeypatch) -> None:
    calls = _spy(monkeypatch)
    layer = _layer()
    with _split(True, True):
        y = layer(mx.zeros((1, 70, 128), dtype=mx.float32))
    assert y.dtype == mx.float32 and calls["nax"][0][0] == (70, 128)


def test_install_swaps_quantized_linears_and_only_the_router() -> None:
    plain = nn.QuantizedLinear(128, 64, bias=False, group_size=64, bits=8)
    other = nn.Linear(128, 64)
    router = nn.Linear(128, 64)
    already = _layer()
    got = nax_raw.install(
        [("a", plain), ("b", other), ("c", already), ("mlp.gate", router)]
    )
    assert got == {"nax_raw": 1, "dense_block": 1}
    assert type(plain) is nax_raw.NaxRawLinear
    assert type(router) is nax_raw.DenseBlockLinear and type(other) is nn.Linear
    assert nax_raw.install([("a", plain)]) == {
        "nax_raw": 0,
        "dense_block": 0,
    }  # idempotent
