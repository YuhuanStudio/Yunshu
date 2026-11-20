"""hc_rows: a window's hyper-connection sublayer equals the one-token decode path position by position."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

hc = pytest.importorskip("mlx_vlm.models.deepseek_v4.hyper_connection")


def test_window_matches_single_token_rows():
    from yunshu_engine.kernels import hc_rows

    stock = hc.HyperConnection.apply_branch
    cfg = SimpleNamespace(
        hc_mult=4, hc_sinkhorn_iters=3, hc_eps=1e-6, rms_norm_eps=1e-6, hidden_size=4096
    )
    conn = hc.HyperConnection(cfg)
    conn.eval()
    conn.fn = mx.random.normal(conn.fn.shape) * 0.05
    conn.base = mx.random.normal(conn.base.shape) * 0.1
    x = mx.random.normal((1, 4, 4, 4096)).astype(mx.bfloat16)
    w = mx.random.normal((4096,)).astype(mx.bfloat16)

    def norm(v):
        return mx.fast.rms_norm(v, None, 1e-6)

    def branch(v):
        return v * w + 1

    rows = mx.concatenate(
        [stock(conn, x[:, i : i + 1], norm, branch) for i in range(4)], axis=1
    )
    try:
        assert hc_rows.install()
        got = conn.apply_branch(x, norm, branch)
        mx.eval(rows, got)
        assert mx.array_equal(got, rows)
    finally:
        hc.HyperConnection.apply_branch = stock
        hc_rows._DONE["installed"] = False
