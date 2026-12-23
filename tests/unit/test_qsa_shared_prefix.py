"""SPEC-32: concurrent rows over one restored checkpoint share its K/V rows; appends never write the shared buffer."""

import pytest

from yunshu_engine import engagement

mx = pytest.importorskip("mlx.core")

from tests.support.qsa_segments import install_reader  # noqa: E402
from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity as cap  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_and_patch(monkeypatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(cap, "index_step", 8)
    monkeypatch.setattr(cap, "seg_min", 16)
    monkeypatch.setattr(cap, "seg_tail", 8)
    monkeypatch.setattr(cap, "seg_rows_max", 2)
    install_reader(monkeypatch)
    cap.install()
    engagement.reset()
    yield
    cap.uninstall()
    mx.set_default_device(previous)


def _cache():
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    return QSAKVCache()


def _kv(n, start, dtype=mx.bfloat16):
    base = mx.arange(start, start + n, dtype=mx.float32).reshape(1, 1, n, 1)
    return mx.broadcast_to(base, (1, 2, n, 4)).astype(dtype)


def _entry(n=20):
    c = _cache()
    c.update_and_fetch(_kv(n, 0), _kv(n, 1000))
    keys = (mx.arange(n * 4, dtype=mx.float32).reshape(1, n, 4) + 7).astype(mx.bfloat16)
    c.update_indexer(keys, mx.arange(n, dtype=mx.int64)[None])
    mx.eval(c.keys, c.values, c.index_keys, c.index_position_ids)
    return c


def _snapshot(c):
    k, v = c.keys, c.values
    mx.eval(k, v)
    return k[..., : c.offset, :], v[..., : c.offset, :]


def test_restore_reads_the_source_rows_and_copies_the_indexer():
    src = _entry(20)
    want_k, want_v = _snapshot(src)
    row = src.restore_shared(tail_hint=8)
    assert row.offset == 20 and row._seg_shared
    assert engagement.value("qsa.index_capacity.merges") == 0
    got_k, got_v = _snapshot(row)
    assert mx.array_equal(got_k, want_k) and mx.array_equal(got_v, want_v)
    assert mx.array_equal(row.index_keys, src.index_keys)
    assert row._index_keys is not src._index_keys  # per-token arrays are the row's own


def test_row_appends_of_any_width_leave_the_source_untouched():
    src = _entry(20)
    want_k, want_v = _snapshot(src)
    want_idx = src.index_keys
    mx.eval(want_idx)
    row = src.restore_shared(tail_hint=8)
    merges = engagement.value("qsa.index_capacity.merges")
    # a suffix-prefill chunk (5 rows, wider than seg_rows_max) and decode steps (2 rows), more than seg_tail in all
    nxt = 20
    for n in (5, 2, 2, 2, 2, 2, 2, 2):
        got = row.update_segments(_kv(n, nxt), _kv(n, 1000 + nxt))
        assert got is not None and got[0].shape[2] == nxt + n
        nxt += n
    mx.eval(*row.kv_buffers())
    assert (
        row.offset == nxt and engagement.value("qsa.index_capacity.merges") == merges
    )  # the tail grew, the prefix was never rebuilt
    assert row._seg_shared and row._seg_t == nxt - 20
    after_k, after_v = _snapshot(src)
    assert mx.array_equal(after_k, want_k) and mx.array_equal(after_v, want_v)
    more = (mx.arange(8, dtype=mx.float32).reshape(1, 2, 4) + 99).astype(mx.bfloat16)
    row.update_indexer(more, mx.arange(20, 22, dtype=mx.int64)[None])
    mx.eval(row.index_keys)
    assert mx.array_equal(src.index_keys, want_idx) and src.index_keys.shape[1] == 20
    # the logical rows of the row are the source rows then the appended ones
    full = row.keys
    assert full.shape[2] == nxt
    assert mx.array_equal(full[..., :20, :], want_k)
    assert mx.array_equal(full[..., 20:25, :], _kv(5, 20))


def test_trim_below_the_tail_and_into_the_prefix_never_writes_the_source():
    src = _entry(20)
    want_k, _ = _snapshot(src)
    row = src.restore_shared(tail_hint=8)
    row.update_segments(_kv(2, 20), _kv(2, 1020))
    row.trim(2)  # inside the tail: no merge
    assert row._seg_shared and row._seg_t == 0 and row.offset == 20
    row.trim(3)  # into the shared prefix: re-viewed at its exact length
    assert row.offset == 17 and row._seg_shared
    row.update_and_fetch(
        _kv(4, 17), _kv(4, 1017)
    )  # base append: grows into a fresh buffer
    mx.eval(row.keys)
    assert not row._seg_shared
    after_k, _ = _snapshot(src)
    assert mx.array_equal(after_k, want_k)
    assert mx.array_equal(row.keys[..., 17:21, :], _kv(4, 17))


def test_tail_beyond_the_cap_merges_into_a_private_prefix(monkeypatch):
    monkeypatch.setattr(cap, "seg_tail_max", 6)
    src = _entry(20)
    want_k, _ = _snapshot(src)
    row = src.restore_shared(tail_hint=4)
    nxt = 20
    for _ in range(5):
        row.update_segments(_kv(2, nxt), _kv(2, 1000 + nxt))
        nxt += 2
    mx.eval(*row.kv_buffers())
    assert not row._seg_shared and engagement.value("qsa.index_capacity.merges") >= 1
    assert row.offset == nxt
    after_k, _ = _snapshot(src)
    assert mx.array_equal(after_k, want_k)


def test_split_capture_is_frozen_and_restores_with_its_tail():
    src = _entry(20)
    row = src.restore_shared(tail_hint=8)
    row.update_segments(_kv(5, 20), _kv(5, 1020))
    targets: list = []
    entry = row.capture_split(targets)
    assert entry is not None and entry.offset == 25 and entry._seg_frozen
    assert len(targets) == 2
    row.update_segments(_kv(2, 25), _kv(2, 1025))  # the live row keeps appending
    mx.eval(*row.kv_buffers(), *targets)
    # reading the frozen entry flattens without rebinding it
    flat = entry.keys
    assert flat.shape[2] == 25 and entry._seg_t == 5
    assert mx.array_equal(flat[..., 20:25, :], _kv(5, 20))
    again = entry.restore_shared(tail_hint=8)
    assert again.offset == 25 and again._seg_t == 5 and again._seg_shared
    assert mx.array_equal(again.keys[..., :25, :], flat)


def test_flat_cache_has_no_split_view():
    src = _entry(20)
    assert src.split_view() is None and src.capture_split([]) is None
    assert (
        src.kv_nbytes() == 2 * 2 * 20 * 4 * 2
    )  # K and V, 2 heads, 20 rows, 4 dims, bf16
