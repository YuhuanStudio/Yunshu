"""window_rows: inside a decode window a marked layer's rows equal the one-token calls, bit for bit; T=1 and unmarked layers keep the stock calls."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine import fallbacks
from yunshu_engine.blocks import linear as shared_linear
from yunshu_engine.kernels import window_rows

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

K, N = 1024, 1024


@pytest.fixture(autouse=True)
def installed(monkeypatch):
    from yunshu_engine.kernels.omlx import row_exact_qmv

    monkeypatch.setattr(
        shared_linear, "_QUANTIZED_LINEAR", row_exact_qmv.quantized_linear
    )
    window_rows.install()
    fallbacks.reset()
    yield
    window_rows.uninstall()


def test_quantized_projection_routes_to_registered_provider(monkeypatch):
    calls = []

    def stub(linear, x):
        calls.append(x.shape)
        return mx.zeros((*x.shape[:-1], N), dtype=x.dtype)

    monkeypatch.setattr(shared_linear, "_QUANTIZED_LINEAR", stub)
    lin = _qlinear()
    window_rows.mark(lin)
    with window_rows.window():
        out = lin(_x(3))
    assert calls and out.shape == (1, 3, N)


def test_quantized_window_without_provider_raises(monkeypatch):
    monkeypatch.setattr(shared_linear, "_QUANTIZED_LINEAR", None)
    lin = _qlinear()
    window_rows.mark(lin)
    with pytest.raises(
        RuntimeError, match="no row-exact quantized projection registered"
    ):
        with window_rows.window():
            lin(_x(3))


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


def test_quad_k_layout_takes_the_quad_tile_not_a_per_row_fallback():
    from yunshu_engine.kernels.omlx import row_exact_qmv

    lin, x = (
        _qlinear(k=64, n=256),
        _x(4, k=64),
    )  # K=64: MLX's qmv_quad one-row dispatch, served by the quad tile
    want = _rows(lin, x)
    window_rows.mark(lin)
    before = row_exact_qmv.QUAD_STATS["calls"]
    assert mx.array_equal(_window(lin, x), want)
    assert row_exact_qmv.QUAD_STATS["calls"] > before


def test_dense_linear_the_gemv_cannot_take_runs_per_row_and_is_counted():
    mx.random.seed(5)
    # K >= 16 N: MLX's split-K GEMV, the multi-row kernel refuses it
    lin = nn.Linear(4096, 64, bias=False)
    lin.set_dtype(mx.bfloat16)
    x = _x(4, 4096)
    want = _rows(lin, x)
    window_rows.mark(lin)
    assert mx.array_equal(_window(lin, x), want)
    assert fallbacks.counts()["window_rows_dense"]["count"] >= 1


@pytest.mark.parametrize("t", [2, 4, 8])
@pytest.mark.parametrize("head", [False, True])
def test_bf16_projection_window_takes_the_multi_row_gemv_not_a_per_row_fallback(
    monkeypatch, t, head
):
    from yunshu_engine.kernels import row_lockstep

    mx.random.seed(5)
    calls = []
    real = row_lockstep.rows_matmul
    monkeypatch.setattr(
        row_lockstep,
        "rows_matmul",
        lambda *a, **k: calls.append(a[1].shape) or real(*a, **k),
    )
    if head:
        mod = nn.Embedding(N, K)
        mod.set_dtype(mx.bfloat16)
        one = lambda x: mod.as_linear(x)  # noqa: E731
    else:
        mod = nn.Linear(K, N, bias=False)
        mod.set_dtype(mx.bfloat16)
        one = mod
    x = _x(t)
    want = mx.concatenate([one(x[:, i : i + 1]) for i in range(t)], axis=1)
    window_rows.mark(mod)
    with window_rows.window():
        got = one(x)
    assert mx.array_equal(got, want).item()
    assert calls, "the multi-row GEMV did not run"
    assert "window_rows_dense" not in fallbacks.counts()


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
        got = window_rows._STATE["sdpa"](q, k, v, scale=scale, mask=mask)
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


# -- a wrapped sliding-window cache: a window leaves the layout and the attention bits of T one-token decodes -------------------
def _kv(n, seed):
    mx.random.seed(seed)
    k = (mx.random.normal((1, 2, n, 64)) * 0.5).astype(mx.bfloat16)
    v = (mx.random.normal((1, 2, n, 64)) * 0.5).astype(mx.bfloat16)
    return k, v


def _wrapped_rotating(prompt=200, max_size=64):
    from mlx_vlm.models.cache import RotatingKVCache

    c = RotatingKVCache(max_size=max_size)
    k, v = _kv(prompt, 3)
    c.update_and_fetch(k, v)  # a long prompt: one concat call, like prefill
    for i in range(3):  # a few decode steps, so the buffer is rotated, not just trimmed
        ki, vi = _kv(1, 10 + i)
        c.update_and_fetch(ki, vi)
    return c


def _state(c):
    mx.eval(c.keys, c.values)
    return c.keys, c.values, c.offset, c._idx


def _sequential_decode(c, q, k, v):
    outs = []
    for i in range(q.shape[2]):
        keys, values = c.update_and_fetch(k[:, :, i : i + 1], v[:, :, i : i + 1])
        outs.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, i : i + 1], keys, values, scale=0.125, mask=None
            )
        )
    return mx.concatenate(outs, axis=2)


@pytest.mark.parametrize("t", [2, 4, 5])
def test_a_window_on_a_wrapped_sliding_cache_equals_t_one_token_decodes(t):
    mx.random.seed(5)
    q = mx.random.normal((1, 4, t, 64)).astype(mx.bfloat16)
    k, v = _kv(t, 7)
    a, b = _wrapped_rotating(), _wrapped_rotating()
    want = _sequential_decode(a, q, k, v)
    with window_rows.window():
        window_rows.bind_cache(b)
        keys, values = b.update_and_fetch(k, v)
        mask = mx.ones(
            (t, keys.shape[2]), dtype=mx.bool_
        )  # the T-row mask a model builds for the concatenated layout
        got = window_rows._STATE["sdpa"](q, keys, values, scale=0.125, mask=mask)
    assert mx.array_equal(got, want)
    ka, va, oa, ia = _state(a)
    kb, vb, ob, ib = _state(b)
    assert (oa, ia) == (ob, ib) and mx.array_equal(ka, kb) and mx.array_equal(va, vb)


@pytest.mark.parametrize("kept", [1, 2, 3])
def test_a_partly_accepted_window_replays_the_kept_rows_one_token_at_a_time(kept):
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    t = 4
    k, v = _kv(t, 9)
    a, b = _wrapped_rotating(), window_rows.bind_cache(_wrapped_rotating())
    for i in range(kept):
        a.update_and_fetch(k[:, :, i : i + 1], v[:, :, i : i + 1])
    txn = start_speculative_cache([b], t)
    with window_rows.window():
        b.update_and_fetch(k, v)
    with window_rows.replay():
        txn.commit([kept])
    ka, va, oa, ia = _state(a)
    kb, vb, ob, ib = _state(b)
    assert (oa, ia) == (ob, ib) and mx.array_equal(ka, kb) and mx.array_equal(va, vb)


def test_window_rows_has_no_registry_of_its_own():
    assert not hasattr(window_rows, "register_quantized_linear")
    assert not hasattr(window_rows, "_QUANTIZED_LINEAR")


def test_a_marked_module_in_an_open_window_goes_through_the_router(monkeypatch):
    seen = []
    real = shared_linear.window_route

    def counting(m, **kw):
        seen.append((m, kw["depth"], kw["marked"]))
        return real(m, **kw)

    monkeypatch.setattr(shared_linear, "window_route", counting)
    lin = _qlinear()
    window_rows.mark(lin)
    monkeypatch.setattr(
        shared_linear, "_QUANTIZED_LINEAR", lambda l, x: mx.zeros((*x.shape[:-1], N))
    )
    with window_rows.window():
        lin(_x(3))
    assert seen and seen[-1] == (3, 1, True)
