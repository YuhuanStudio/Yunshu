"""window_rows: inside a decode window a marked layer's rows equal the one-token calls, bit for bit; T=1 and unmarked layers keep the stock calls."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine import fallbacks
from yunshu_engine.kernels import window_rows

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

K, N = 1024, 1024


@pytest.fixture(autouse=True)
def installed():
    window_rows.install()
    fallbacks.reset()
    yield
    window_rows.uninstall()


def _qlinear(k=K, n=N, bits=4, seed=0):
    mx.random.seed(seed)
    lin = nn.Linear(k, n, bias=False)
    lin.weight = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
    return nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits)


def _x(t, k=K, seed=1):
    mx.random.seed(seed)
    return mx.random.normal((1, t, k)).astype(mx.bfloat16)


def _rows(module, x):
    return mx.concatenate([module(x[:, i : i + 1]) for i in range(x.shape[1])], axis=1)


def _window(module, x):
    with window_rows.window():
        return module(x)


@pytest.mark.parametrize("t", [2, 4, 8])
def test_quantized_linear_window_equals_one_token_calls(t):
    lin, x = _qlinear(), _x(t)
    want = _rows(lin, x)
    window_rows.mark(lin)
    assert mx.array_equal(_window(lin, x), want)


def test_control_the_stock_multi_row_call_is_not_the_one_row_call():
    for k, n in ((1024, 1024), (2048, 4096), (4096, 4096)):
        lin = _qlinear(k, n)
        for t in (2, 4, 8):
            x = _x(t, k)
            if not mx.array_equal(lin(x), _rows(lin, x)):
                return
    pytest.skip(
        "this MLX build's stock window projection already equals the one-row call"
    )


def test_one_token_and_outside_the_window_the_call_is_stock():
    lin, x = _qlinear(), _x(4)
    stock_window, one = lin(x), lin(x[:, :1])
    window_rows.mark(lin)
    assert mx.array_equal(
        lin(x), stock_window
    )  # not inside window(): prefill keeps the stock call
    with window_rows.window():
        assert mx.array_equal(lin(x[:, :1]), one)


def test_an_unmarked_layer_is_untouched_inside_the_window():
    lin, x = _qlinear(), _x(4)
    stock = lin(x)
    assert mx.array_equal(_window(lin, x), stock)


def test_tied_quantized_head_window_equals_one_token_calls():
    mx.random.seed(3)
    emb = nn.QuantizedEmbedding(4096, K, group_size=64, bits=4)
    x = _x(4)
    want = mx.concatenate([emb.as_linear(x[:, i : i + 1]) for i in range(4)], axis=1)
    assert not mx.array_equal(emb.as_linear(x), want)
    window_rows.mark(emb)
    with window_rows.window():
        assert mx.array_equal(emb.as_linear(x), want)


def test_unsupported_layout_runs_per_row_and_is_counted():
    lin, x = (
        _qlinear(k=64, n=256),
        _x(4, k=64),
    )  # K=64: stock one-row dispatch the kernel does not transcribe
    want = _rows(lin, x)
    window_rows.mark(lin)
    assert mx.array_equal(_window(lin, x), want)
    assert fallbacks.counts().get("row_exact_qmv_layout", {}).get("count", 0) >= 1


def test_dense_linear_runs_per_row_and_is_counted():
    mx.random.seed(5)
    lin = nn.Linear(K, N, bias=False)
    lin.set_dtype(mx.bfloat16)
    x = _x(4)
    want = _rows(lin, x)
    window_rows.mark(lin)
    assert mx.array_equal(_window(lin, x), want)
    assert fallbacks.counts()["window_rows_dense"]["count"] >= 1


def _attn_inputs(t, s=300, heads=8, kv_heads=2, d=128):
    mx.random.seed(7)
    q = mx.random.normal((1, heads, t, d)).astype(mx.bfloat16)
    k = mx.random.normal((1, kv_heads, s, d)).astype(mx.bfloat16)
    v = mx.random.normal((1, kv_heads, s, d)).astype(mx.bfloat16)
    return q, k, v


def _decode_rows(q, k, v, scale, t):
    s = k.shape[2]
    return mx.concatenate(
        [
            mx.fast.scaled_dot_product_attention(
                q[:, :, i : i + 1],
                k[:, :, : s - (t - 1 - i)],
                v[:, :, : s - (t - 1 - i)],
                scale=scale,
                mask=None,
            )
            for i in range(t)
        ],
        axis=2,
    )


@pytest.mark.parametrize("t", [2, 4])
@pytest.mark.parametrize("kind", ["causal", "array"])
def test_window_attention_equals_per_position_decode_calls(t, kind):
    q, k, v = _attn_inputs(t)
    s, scale = k.shape[2], 128**-0.5
    if kind == "causal":
        mask = "causal"
    else:
        rows = mx.arange(t)[:, None] + (s - t)
        mask = mx.where(mx.arange(s)[None, :] <= rows, 0.0, -1e9).astype(mx.bfloat16)
    want = _decode_rows(q, k, v, scale, t)
    with window_rows.window():
        got = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    assert mx.array_equal(got, want)


def test_attention_outside_the_window_and_at_one_row_is_stock():
    q, k, v = _attn_inputs(4)
    scale = 128**-0.5
    stock = window_rows._STATE["stock"][4]
    assert mx.array_equal(
        mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal"),
        stock(q, k, v, scale=scale, mask="causal"),
    )
    one = stock(q[:, :, :1], k, v, scale=scale, mask=None)
    with window_rows.window():
        assert mx.array_equal(
            mx.fast.scaled_dot_product_attention(
                q[:, :, :1], k, v, scale=scale, mask=None
            ),
            one,
        )


def test_install_is_idempotent_and_mark_counts_layers():
    stock_call = nn.QuantizedLinear.__call__
    assert window_rows.install()
    assert nn.QuantizedLinear.__call__ is stock_call
    model = nn.Sequential(
        _qlinear(),
        nn.Linear(4, 4),
        nn.QuantizedEmbedding(128, 64, group_size=64, bits=4),
    )
    assert window_rows.mark(model) == 3
