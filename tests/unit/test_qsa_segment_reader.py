"""The split K / V cache and the dispatcher that reads it: without the reader the cache hands out joined arrays."""

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine import engagement  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import qsa_decode_strided as strided  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity as cap  # noqa: E402


@pytest.fixture(autouse=True)
def patched(monkeypatch):
    monkeypatch.setattr(cap, "seg_min", 16)
    monkeypatch.setattr(cap, "seg_tail", 8)
    monkeypatch.setattr(cap, "seg_rows_max", 2)
    strided.install()
    cap.install()
    yield
    cap.uninstall()
    strided.uninstall()


def _kv(n, start):
    base = mx.arange(start, start + n, dtype=mx.float32).reshape(1, 1, n, 1)
    return mx.broadcast_to(base, (1, 2, n, 4)).astype(mx.bfloat16)


def _step(c, n):
    """One append and the attention call a short (dense) prefill makes of what it returns."""
    at = c.offset
    keys, values = c.update_and_fetch(_kv(n, at), _kv(n, at))
    out = cap._language().dispatch_qsa_attention(
        _kv(n, 0),
        keys,
        values,
        mx.zeros((1, 2, n, 1), mx.uint32),
        mx.arange(at + 1, at + n + 1)[None],
        cache=c,
        scale=0.5,
        block_size=4,
        causal=True,
        mask=mx.ones((1, 1, n, at + n), mx.bool_),
        mask_factory=None,
    )
    mx.eval(out)
    return keys


def test_a_split_cache_whose_reader_is_uninstalled_hands_out_joined_rows():
    c = cap._language().QSAKVCache()
    c._qwen4_head_segments = True  # appends go to a tail beside the main buffer
    c.update_and_fetch(_kv(20, 0), _kv(20, 0))
    assert isinstance(_step(c, 2), cap.SegmentedKV) and c._seg_t == 2
    strided.uninstall()  # what another test (or a restore) does while the cache is alive
    before = engagement.value("qsa.index_capacity.pair_unreadable")
    keys = _step(c, 2)
    assert not isinstance(keys, cap.SegmentedKV) and keys.shape[2] == c.offset == 24
    assert engagement.value("qsa.index_capacity.pair_unreadable") == before + 1
    assert c._seg_t == 0
    assert [int(x) for x in keys[0, 0, :, 0].astype(mx.float32).tolist()] == list(
        range(24)
    )
    strided.install()
    assert isinstance(_step(c, 2), cap.SegmentedKV)
