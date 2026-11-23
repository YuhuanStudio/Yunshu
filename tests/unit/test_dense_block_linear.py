"""DenseBlockLinear: the MoE router in split prefill math multiplies fixed 2048-row blocks (the full-chunk kernel)."""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

from yunshu_engine.kernels import gdn_prefill, nax_raw  # noqa: E402


@pytest.fixture(autouse=True)
def _restore():
    saved = dict(gdn_prefill._STATE)
    yield
    gdn_prefill._STATE.clear()
    gdn_prefill._STATE.update(saved)


def _lin(n=8, k=16):
    lin = nn.Linear(k, n, bias=False)
    lin.__class__ = nax_raw.DenseBlockLinear
    return lin


def test_a_span_runs_padded_full_chunk_matmuls_and_returns_the_real_rows(
    monkeypatch,
):
    shapes = []
    real = mx.matmul

    def spy(a, b):
        shapes.append(tuple(a.shape))
        return real(a, b)

    monkeypatch.setattr(mx, "matmul", spy)
    gdn_prefill._STATE.update(enabled=True, split=True)
    lin = _lin()
    x = mx.random.normal((1, 100, 16)).astype(mx.bfloat16)
    with gdn_prefill.prefill_scope(True):
        y = lin(x)
    assert y.shape == (1, 100, 8)
    assert shapes == [
        (2048, 16)
    ]  # 100 rows pad to one full 2048-row chunk, a 2-D matmul
    mx.eval(y)


def test_install_swaps_only_plain_linear_and_stock_runs_outside_split():
    lin = nn.Linear(16, 8, bias=False)
    q = nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=8)
    out = nax_raw.install([("layers.0.mlp.gate", lin), ("b", q)])
    assert out["dense_block"] == 1 and isinstance(lin, nax_raw.DenseBlockLinear)
    assert type(q) is nn.QuantizedLinear or isinstance(q, nax_raw.NaxRawLinear)
    x = mx.ones((1, 5, 16))
    gdn_prefill._STATE.update(enabled=True, split=False)
    assert mx.array_equal(lin(x), nn.Linear.__call__(lin, x))
