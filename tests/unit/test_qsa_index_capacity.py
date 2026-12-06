"""QSAKVCache's capacity-backed indexer storage: views bit-equal to upstream's concatenation, adoption, trim, snapshots."""

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity as cap  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_and_patch(monkeypatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(cap, "index_step", 8)
    cap.install()
    yield
    cap.uninstall()
    mx.set_default_device(previous)


def _cache():
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    return QSAKVCache()


def _chunks(sizes, pos_ndim=2):
    start = 0
    for n in sizes:
        keys = (mx.arange(n * 4, dtype=mx.float32).reshape(1, n, 4) + start).astype(
            mx.bfloat16
        )
        pos = mx.arange(start, start + n, dtype=mx.int64)
        pos = pos[None] if pos_ndim == 2 else mx.broadcast_to(pos, (3, 1, n))
        yield keys, pos
        start += n


@pytest.mark.parametrize("pos_ndim", [2, 3])
def test_update_equals_concatenate(pos_ndim):
    c = _cache()
    ks, ps = [], []
    for keys, pos in _chunks([5, 1, 1, 9, 1, 20, 1], pos_ndim):
        out_k, out_p = c.update_indexer(keys, pos)
        ks.append(keys)
        ps.append(pos)
        want_k = mx.concatenate(ks, axis=1)
        want_p = mx.concatenate(ps, axis=-1)
        assert out_k.shape == want_k.shape and mx.array_equal(out_k, want_k)
        assert out_p.shape == want_p.shape and mx.array_equal(out_p, want_p)
        assert mx.array_equal(c.index_keys, want_k)
        assert mx.array_equal(c.index_position_ids, want_p)
    assert c._index_keys.shape[1] % 8 == 0 and c._index_keys.shape[1] >= 38


def test_capacity_is_not_visible_to_readers():
    c = _cache()
    for keys, pos in _chunks([3]):
        c.update_indexer(keys, pos)
    assert c._index_keys.shape[1] == 8 and c.index_keys.shape[1] == 3
    assert c.index_position_ids.shape[-1] == 3
    assert c.state[2].shape[1] == 3 and c.state[3].shape[-1] == 3 or c.keys is None


def test_setter_adopts_external_array_then_appends():
    c = _cache()
    keys, pos = next(_chunks([6]))
    c.index_keys = keys
    c.index_position_ids = pos
    assert c._index_offset == 6 and c.index_keys.shape[1] == 6
    more_k, more_p = next(_chunks([2]))
    c.update_indexer(more_k, more_p + 6)
    assert mx.array_equal(c.index_keys, mx.concatenate([keys, more_k], axis=1))
    assert c.index_position_ids.shape[-1] == 8
    c.index_keys = None
    assert c.index_keys is None and c._index_offset == 0


def test_mrope_promotion():
    c = _cache()
    k1, p1 = next(_chunks([4], 2))
    c.update_indexer(k1, p1)
    k2, p2 = next(_chunks([3], 3))
    out_k, out_p = c.update_indexer(k2, p2 + 4)
    assert out_p.shape == (3, 1, 7)
    assert mx.array_equal(out_p[0, :, :4], p1)


def test_trim_lowers_in_place_and_keeps_whole_blocks():
    c = _cache()
    for keys, pos in _chunks([10]):
        c.update_indexer(keys, pos)
    c.keys = mx.zeros((1, 1, 10, 2))
    c.values = mx.zeros((1, 1, 10, 2))
    c.offset = 10
    c.index_block_keys = mx.zeros((1, 1, 5, 4))
    c.index_block_ratio = 2
    backing = c._index_keys
    assert c.trim(3) == 3
    assert c._index_keys is backing and c.index_keys.shape[1] == 7
    assert c.index_block_keys.shape[2] == 3
    k, p = next(_chunks([1]))
    c.update_indexer(k, p + 7)
    assert c._index_keys is backing and c.index_keys.shape[1] == 8


def test_snapshot_round_trip_stores_logical_length_only():
    from mlx_vlm.apc_adapters import clone_cache_entry

    c = _cache()
    for keys, pos in _chunks([5, 1, 1]):
        c.update_indexer(keys, pos)
    c.keys = mx.zeros((1, 1, 7, 2))
    c.values = mx.zeros((1, 1, 7, 2))
    c.offset = 7
    snap = clone_cache_entry(c, min_capacity_tokens=None, eval_targets=[])
    assert snap.index_keys.shape[1] == 7 and snap.index_position_ids.shape[-1] == 7
    assert snap._index_keys.shape[1] == 7
    want = c.index_keys
    mx.eval(want)
    k, p = next(_chunks([1]))
    c.update_indexer(k, p + 7)
    assert mx.array_equal(snap.index_keys, want)
    restored = _cache()
    restored.state = snap.state
    assert restored.index_keys.shape[1] == 7
    restored.update_indexer(k, p + 7)
    assert mx.array_equal(restored.index_keys, c.index_keys)


def test_apc_share_adoption_of_views():
    c = _cache()
    for keys, pos in _chunks([9]):
        c.update_indexer(keys, pos)
    short = _cache()
    short.index_keys = c.index_keys[:, :5]
    short.index_position_ids = c.index_position_ids[..., :5]
    assert short.index_keys.shape[1] == 5 and short.index_position_ids.shape[-1] == 5


def test_uninstall_restores_concatenating_upstream():
    cap.uninstall()
    c = _cache()
    assert not hasattr(c, "_index_keys")
    keys, pos = next(_chunks([2]))
    c.update_indexer(keys, pos)
    assert c.index_keys.shape[1] == 2
    cap.install()


def test_trim_and_append_never_write_into_an_adopted_array():
    c = _cache()
    keys, pos = next(_chunks([6]))
    mx.eval(keys, pos)
    snapshot = mx.array(keys)
    c.index_keys = keys
    c.index_position_ids = pos
    c.keys = mx.zeros((1, 1, 6, 2))
    c.values = mx.zeros((1, 1, 6, 2))
    c.offset = 6
    assert c.trim(2) == 2
    k, p = next(_chunks([1]))
    c.update_indexer(k + 100, p + 4)
    mx.eval(c.index_keys, keys)
    assert mx.array_equal(keys, snapshot)
    assert c.index_keys.shape[1] == 5 and mx.array_equal(
        c.index_keys[:, :4], keys[:, :4]
    )
    assert mx.array_equal(c.index_keys[:, 4:], (k + 100))


def test_blocks_f32_is_kept_per_bank_array():
    from yunshu_engine.arch.qwen4.kernels.qsa_fused_select import _blocks_f32

    c = _cache()
    bank = mx.ones((1, 1, 3, 4), dtype=mx.bfloat16)
    first = _blocks_f32(c, bank)
    assert first.dtype == mx.float32 and _blocks_f32(c, bank) is first
    other = (
        bank + 1
    )  # a new bank array (a completed block, a trim, an APC restore): the copy follows it
    assert _blocks_f32(c, other) is not first
    assert _blocks_f32(c, mx.zeros((1, 1, 0, 4), dtype=mx.bfloat16)) is None
    assert _blocks_f32(None, bank) is None


def test_tiny_model_prefill_decode_trim_decode_matches_the_concatenating_class():
    from tests.support.round_driver_flashnext_support import make_tiny

    lm, _ = make_tiny()
    ids = mx.array([[(7 * i + 3) % 50 for i in range(41)]], dtype=mx.int32)

    def run():
        cache = lm.make_cache()
        lm(ids[:, :30], cache=cache, return_hidden=True, skip_logits=True)
        outs = []
        for t in range(30, 36):
            outs.append(lm(ids[:, t : t + 1], cache=cache).logits)
        for c in cache:
            if hasattr(c, "index_block_keys") and c.keys is not None:
                c.trim(3)
        for t in range(36, 41):
            outs.append(lm(ids[:, t : t + 1], cache=cache).logits)
        blocks = [
            c.index_block_keys
            for c in cache
            if getattr(c, "index_block_keys", None) is not None
        ]
        keys = [
            c.index_keys for c in cache if getattr(c, "index_keys", None) is not None
        ]
        mx.eval(outs, blocks, keys)
        return outs, blocks, keys

    patched = run()
    cap.uninstall()
    plain = run()
    cap.install()
    assert len(patched[2]) and len(patched[2]) == len(plain[2])
    assert len(patched[1]) == len(plain[1]) > 0, "the tiny model must pool blocks"
    for group in range(3):
        for a, b in zip(patched[group], plain[group], strict=True):
            assert a.shape == b.shape and mx.array_equal(a, b)
