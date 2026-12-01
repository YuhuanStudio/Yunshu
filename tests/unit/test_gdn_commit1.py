"""A one-row window's own commit (state + conv tail from the window kernel) equals the window kernel plus the replay."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen35 import tree_verify as tv
from yunshu_engine.kernels import gdn_replay

GEOMETRIES = [(2, 4, 128, 64), (16, 32, 128, 128), (16, 48, 128, 128)]


def _case(hk, hv, dk, dv, seed):
    mx.random.seed(seed)
    layer = SimpleNamespace(
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        A_log=mx.random.normal((hv,)).astype(mx.bfloat16),
        dt_bias=mx.random.normal((hv,)).astype(mx.bfloat16),
    )
    channels = 2 * hk * dk + hv * dv
    bf = mx.bfloat16
    return dict(
        layer=layer,
        state=(0.3 * mx.random.normal((1, hv, dv, dk))).astype(mx.float32),
        q=mx.random.normal((1, 1, hk, dk)).astype(bf),
        k=mx.random.normal((1, 1, hk, dk)).astype(bf),
        v=mx.random.normal((1, 1, hv, dv)).astype(bf),
        a=mx.random.normal((1, 1, hv)).astype(bf),
        b=mx.random.normal((1, 1, hv)).astype(bf),
        conv_prev=mx.random.normal((1, 3, channels)).astype(bf),
        mixed=mx.random.normal((1, 1, channels)).astype(bf),
    )


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_one_row_commit_is_bit_identical_to_window_plus_replay(geometry, seed):
    c = _case(*geometry, seed)
    layer = c["layer"]
    assert gdn_replay.tail_fits(layer, c["conv_prev"], c["mixed"])
    parents = mx.array([-1], dtype=mx.int32)
    y0, rows0 = gdn_replay.window(
        layer, c["state"], c["q"], c["k"], c["v"], c["a"], c["b"], parents
    )
    y1, rows1 = gdn_replay.window(
        layer,
        c["state"],
        c["q"],
        c["k"],
        c["v"],
        c["a"],
        c["b"],
        parents,
        commit=(c["conv_prev"], c["mixed"]),
    )
    path = mx.array([0], dtype=mx.int32)
    count = mx.array([1], dtype=mx.int32)
    conv_idx = mx.array([1, 2, 3], dtype=mx.int32)
    want_state, want_tail = rows0.replay_tail(
        layer, c["state"], path, count, c["conv_prev"], c["mixed"], conv_idx
    )
    want_tail_gather = tv.conv_tail(c["conv_prev"], c["mixed"], [0], conv_idx, None)
    state, tail = rows1.committed
    assert mx.array_equal(y1, y0).item()
    assert mx.array_equal(state, want_state).item()
    assert mx.array_equal(tail, want_tail).item()
    assert mx.array_equal(tail, want_tail_gather).item()
    assert rows0.committed is None
