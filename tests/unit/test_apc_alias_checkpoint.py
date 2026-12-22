"""Deferred-checkpoint K/V aliasing (READY-T3 item 4): the captured view survives the decode that
follows the prefill-end capture, the MTP-head component stays on the copying path, and every gate
falls back to the upstream clone.

The alias is only sound because a row's own ``QSAKVCache`` at a segmented offset is append-frozen
after its prefill-end capture: decode appends write the separate ``seg_tail`` buffer
(``update_segments``), every merge and growth rebinds to a fresh buffer, and the base in-place
append writes only rows at or beyond the offset the view was taken at. The MTP head caches are
trimmed during decode (``flashnext._sync`` / ``mtp_head._rollback``), and a base trim lowers the
offset WITHOUT rebinding the buffer, so a later append would write in place inside a captured
view's rows -- those components are passed ``alias=False`` and copied.
"""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.qsa_segments import install_reader  # noqa: E402
from yunshu_engine.apc_manager import _alias_or_clone, _extra_defer_types  # noqa: E402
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
    yield
    cap.uninstall()
    mx.set_default_device(previous)


def _cache():
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    return QSAKVCache()


def _kv(n, start, dtype=mx.bfloat16):
    base = mx.arange(start, start + n, dtype=mx.float32).reshape(1, 1, n, 1)
    return mx.broadcast_to(base, (1, 2, n, 4)).astype(dtype)


def _fill_kv(c, n):
    c.update_and_fetch(_kv(n, 0), _kv(n, 1000))


def _fill_indexer(c, n):
    keys = (mx.arange(n * 4, dtype=mx.float32).reshape(1, n, 4) + 7).astype(mx.bfloat16)
    pos = mx.arange(n, dtype=mx.int64)[None]
    c.update_indexer(keys, pos)


def _prepared(offset=20):
    c = _cache()
    _fill_kv(c, offset)
    _fill_indexer(c, offset)
    mx.eval(c.keys, c.values, c.index_keys, c.index_position_ids)
    return c


def test_qsa_is_an_aliasable_defer_type():
    c = _cache()
    assert type(c) in _extra_defer_types()


def test_alias_view_survives_segmented_decode_and_merge():
    c = _prepared(20)
    want_k = c.keys[..., :20, :]
    want_v = c.values[..., :20, :]
    mx.eval(want_k, want_v)
    targets = []
    captured = _alias_or_clone(
        c, min_capacity_tokens=None, eval_targets=targets, alias=True
    )
    assert captured.offset == 20
    # K/V views + the two indexer arrays (keys, positions); block summaries are None in this setup.
    assert len(targets) == 4
    # decode-sized appends go to the tail buffer; enough of them fills it and merges into a new
    # prefix buffer. The captured view pins the ORIGINAL prefix buffer and must not move.
    nxt = 20
    for _ in range(12):
        got = c.update_segments(_kv(2, nxt), _kv(2, 1000 + nxt))
        assert (
            got is not None
        )  # segmented: offset >= seg_min, single row, n <= seg_rows_max
        nxt += 2
    mx.eval(*c.kv_buffers())
    got_k, got_v = captured.state[0], captured.state[1]
    mx.eval(got_k, got_v)
    assert got_k.shape[2] == 20 and mx.array_equal(got_k[..., :20, :], want_k)
    assert got_v.shape[2] == 20 and mx.array_equal(got_v[..., :20, :], want_v)
    assert c.offset == nxt  # the live cache moved on; the captured view did not


def test_alias_view_survives_base_append_beyond_offset():
    c = _prepared(20)
    want_k = c.keys[..., :20, :]
    mx.eval(want_k)
    captured = _alias_or_clone(c, min_capacity_tokens=None, eval_targets=[], alias=True)
    # a base update_and_fetch (the non-segmented fallback) writes in place, but only at rows >= the
    # offset it starts from -- beyond the captured view's rows.
    c.update_and_fetch(_kv(3, 20), _kv(3, 1020))
    mx.eval(c.keys)
    got_k = captured.state[0]
    mx.eval(got_k)
    assert mx.array_equal(got_k[..., :20, :], want_k)


def test_indexer_is_copied_not_aliased():
    c = _prepared(20)
    want_idx = c.index_keys
    want_pos = c.index_position_ids
    mx.eval(want_idx, want_pos)
    captured = _alias_or_clone(c, min_capacity_tokens=None, eval_targets=[], alias=True)
    snap_idx, snap_pos = captured.state[2], captured.state[3]
    mx.eval(snap_idx, snap_pos)
    # the live indexer keeps appending in place (managed buffer); the captured copy is detached.
    more = (mx.arange(8, dtype=mx.float32).reshape(1, 2, 4) + 99).astype(mx.bfloat16)
    c.update_indexer(more, mx.arange(20, 22, dtype=mx.int64)[None])
    mx.eval(c.index_keys)
    got_idx, got_pos = captured.state[2], captured.state[3]
    mx.eval(got_idx, got_pos)
    assert mx.array_equal(got_idx, want_idx) and mx.array_equal(got_pos, want_pos)
    assert c.index_keys.shape[1] == 22  # live grew; the copy did not


def test_alias_round_trip_matches_the_clone_bit_for_bit():
    from mlx_vlm.apc_adapters import clone_cache_entry

    c = _prepared(20)
    aliased = _alias_or_clone(c, min_capacity_tokens=None, eval_targets=[], alias=True)
    cloned = clone_cache_entry(c, min_capacity_tokens=None, eval_targets=[])
    mx.eval(*[a for a in aliased.state if isinstance(a, mx.array)])
    mx.eval(*[a for a in cloned.state if isinstance(a, mx.array)])
    assert aliased.offset == cloned.offset == 20
    for i in range(len(cloned.state)):
        a, b = aliased.state[i], cloned.state[i]
        if isinstance(a, mx.array):
            assert a.shape == b.shape and mx.array_equal(a, b), f"state[{i}] differs"
        else:
            assert a == b or (a is None and b is None), f"state[{i}] differs"


def test_head_component_is_copied_and_survives_in_place_trim_append():
    # The MTP head rides at the tail with alias=False. Simulate the decode hazard a trim creates:
    # trim lowers the offset without rebinding, then an append writes in place INSIDE the rows a
    # K/V view would have covered. A copy is immune; a view would corrupt.
    c = _prepared(20)
    want_k = c.keys[..., :20, :]
    mx.eval(want_k)
    head = _alias_or_clone(c, min_capacity_tokens=None, eval_targets=[], alias=False)
    c.trim(6)  # offset 20 -> 14, buffer untouched
    c.update_and_fetch(
        _kv(4, 14), _kv(4, 1014)
    )  # in-place write into rows [14:18] < 20
    mx.eval(c.keys)
    got_k = head.state[0]
    mx.eval(got_k)
    assert got_k.shape[2] == 20
    assert mx.array_equal(got_k, want_k)  # the copy kept the original rows


def test_below_segment_threshold_falls_back_to_clone():
    c = _cache()
    _fill_kv(c, 10)  # offset 10 < seg_min 16
    _fill_indexer(c, 10)
    mx.eval(c.keys)
    want_k = c.keys[..., :10, :]
    mx.eval(want_k)
    captured = _alias_or_clone(c, min_capacity_tokens=None, eval_targets=[], alias=True)
    c.trim(4)  # offset 10 -> 6
    c.update_and_fetch(_kv(6, 6), _kv(6, 1006))  # in-place into rows [6:12] < 10
    mx.eval(c.keys)
    got_k = captured.state[0]
    mx.eval(got_k)
    assert mx.array_equal(got_k[..., :10, :], want_k)  # a clone, not a view


def test_multi_row_component_falls_back_to_clone():
    c = _cache()
    _fill_kv(c, 20)
    c.keys = mx.concatenate([c.keys, c.keys], axis=0)  # batch 2
    c.values = mx.concatenate([c.values, c.values], axis=0)
    c.offset = 20
    mx.eval(c.keys)
    want = c.keys[..., :20, :]
    mx.eval(want)
    captured = _alias_or_clone(c, min_capacity_tokens=None, eval_targets=[], alias=True)
    c.keys[..., :20, :] = mx.zeros_like(c.keys[..., :20, :])  # in place, both rows
    mx.eval(c.keys)
    got = captured.state[0]
    mx.eval(got)
    assert got.shape == want.shape and mx.array_equal(got, want)  # a clone survived


def test_non_qsa_component_is_never_aliased():
    from mlx_vlm.models.cache import KVCache

    kv = KVCache()
    kv.update_and_fetch(_kv(20, 0), _kv(20, 1000))
    mx.eval(kv.keys)
    want = kv.keys[..., :20, :]
    mx.eval(want)
    captured = _alias_or_clone(
        kv, min_capacity_tokens=None, eval_targets=[], alias=True
    )
    kv.keys[:, :, :20, :] = mx.zeros((1, 2, 20, 4), dtype=kv.keys.dtype)
    mx.eval(kv.keys)
    got = captured.state[0]
    mx.eval(got)
    assert mx.array_equal(got[..., :20, :], want)  # KVCache is not in the aliasable set


def test_alias_engagement_counted(monkeypatch):
    from yunshu_engine import apc_manager

    seen = []
    monkeypatch.setattr(
        apc_manager._engagement, "count", lambda name, *a, **kw: seen.append(name)
    )
    c = _prepared(20)
    _alias_or_clone(c, min_capacity_tokens=None, eval_targets=[], alias=True)
    assert "apc_checkpoint_component_aliased" in seen
