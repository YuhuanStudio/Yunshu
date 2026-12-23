"""QSAKVCache's capacity-backed indexer storage: views bit-equal to upstream's concatenation, adoption, trim, snapshots."""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.qsa_segments import install_reader  # noqa: E402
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


def _kv(n, start, dtype=mx.float32):
    base = mx.arange(start, start + n, dtype=mx.float32).reshape(1, 1, n, 1)
    return mx.broadcast_to(base, (1, 2, n, 4)).astype(dtype)


def _fill(c, n):
    c.update_and_fetch(_kv(n, 0), _kv(n, 1000))


def _logical(c):
    return c.keys[..., : c.offset, :], c.values[..., : c.offset, :]


@pytest.fixture
def small_segments(monkeypatch):
    monkeypatch.setattr(cap, "seg_min", 16)
    monkeypatch.setattr(cap, "seg_tail", 8)
    monkeypatch.setattr(cap, "seg_rows_max", 2)
    install_reader(monkeypatch)


def test_short_cache_does_not_segment(small_segments):
    c = _cache()
    _fill(c, 10)
    assert c.update_segments(_kv(1, 10), _kv(1, 1010)) is None
    assert c.offset == 10 and c._seg_t == 0


def test_segments_equal_contiguous_through_merges_and_trims(small_segments):
    c = _cache()
    _fill(c, 20)
    want = [i for i in range(20)]
    nxt = 20
    for step in range(30):
        n = 1 + step % 2
        got = c.update_segments(_kv(n, nxt), _kv(n, 1000 + nxt))
        assert got is not None
        ks, vs = got
        want += list(range(nxt, nxt + n))
        nxt += n
        assert ks.shape[2] == len(want) == c.offset
        assert [int(x) for x in ks.dense()[0, 0, :, 0]] == want
        assert [int(x) for x in vs.dense()[0, 0, :, 0]] == [1000 + i for i in want]
        assert c._seg_t <= 8
        if step % 7 == 3:  # a rollback of the last window, inside the tail
            c.trim(1)
            want.pop()
            nxt -= 1
        if (
            step == 15
        ):  # a deep trim reaches into the prefix: one contiguous buffer again
            c.trim(12)
            del want[-12:]
            nxt -= 12
            assert c._seg_t == 0 or c.offset == len(want)
    k, v = _logical(c)
    assert [int(x) for x in k[0, 0, :, 0]] == want
    assert [int(x) for x in v[0, 0, :, 0]] == [1000 + i for i in want]
    assert c.offset == len(want)


def test_state_and_update_and_fetch_see_logical_rows(small_segments):
    c = _cache()
    _fill(c, 20)
    c.update_segments(_kv(2, 20), _kv(2, 1020))
    assert c._seg_t == 2
    assert [a.shape[0] for a in c.kv_buffers()] == [1, 1, 1, 1]
    state_k = c.state[0]
    assert state_k.shape[2] == 22 and int(state_k[0, 0, 21, 0]) == 21
    assert c._seg_t == 0  # reading merged
    c.update_segments(_kv(1, 22), _kv(1, 1022))
    k, v = c.update_and_fetch(_kv(1, 23), _kv(1, 1023))
    assert k.shape[2] == 24 and [int(x) for x in k[0, 0, :, 0]] == list(range(24))
    assert c.offset == 24 and c.kv_buffers()[0].shape[2] >= 24


def test_setting_keys_drops_the_tail(small_segments):
    c = _cache()
    _fill(c, 20)
    c.update_segments(_kv(1, 20), _kv(1, 1020))
    keys, values = c.keys, c.values
    c.keys, c.values = None, None
    assert c._seg_t == 0 and c.kv_buffers() == []
    c.keys, c.values, c.offset = keys, values, 21
    assert c.keys.shape[2] >= 21


# ── SPEC-27 lever (f): the head caches append through the segmented tail ────
# The head lane trims its caches to the landed position every step, and
# KVCache.trim lowers the CAPACITY to the logical length — so every one-token
# draft append took the growth branch (concatenate the whole cache, keys and
# values: 33.6-67.1 MB per step at 64K ctx in the 12-13 trace). A cache carrying
# ``_qwen4_head_segments`` tries update_segments first inside update_and_fetch;
# the logical rows must be bit-identical to the unflagged path — only the storage
# moves. Flagged caches are built by FlashNextHead.make_cache and re-flagged on
# the driver's APC warm-restore path through the head's flag_restored seam
# (round_driver itself carries no family import).


def _dense(x):
    return x.dense() if hasattr(x, "dense") else x


def test_flag_head_segments_marks_each_cache():
    c = _cache()
    out = cap.flag_head_segments([c, None])
    assert getattr(c, "_qwen4_head_segments", False) is True
    assert len(out) == 2 and out[0] is c and out[1] is None
    assert cap.flag_head_segments([]) == []


def test_the_head_seam_flags_restored_caches_for_qwen4():
    """The driver's warm-restore path reaches the flag through the head object (the family
    import lives in the head class, not in round_driver): the qwen4 head flags the restored
    caches, and a head without the hook — every other family's (MtpHead and friends) — is
    found hookless by the driver's getattr and passes its caches through untouched."""
    from yunshu_engine.arch.qwen4.flashnext import FlashNextHead
    from yunshu_engine.round_driver.mtp_head import MtpHead

    caches = [_cache(), _cache()]
    out = object.__new__(FlashNextHead).flag_restored(caches)
    assert all(getattr(c, "_qwen4_head_segments", False) for c in out)
    assert out[0] is caches[0] and out[1] is caches[1]
    # the driver's seam contract: a family without a segmented head tail has no hook
    assert getattr(object.__new__(MtpHead), "flag_restored", None) is None


def test_flagged_one_token_append_takes_the_tail_in_place(small_segments):
    c = _cache()
    _fill(c, 20)  # a wide append: declined (seg_rows_max=2), base path, offset 20
    cap.flag_head_segments([c])
    assert c._seg_t == 0
    before = c.kv_buffers()[0].shape[2]  # the prefix buffer's capacity
    got = c.update_and_fetch(_kv(1, 20), _kv(1, 1020))
    assert c._seg_t == 1  # the tail took it — no growth event
    assert c.kv_buffers()[0].shape[2] == before  # the prefix was not re-copied
    ks = _dense(got[0])
    assert ks.shape[2] == 21 and int(ks[0, 0, 20, 0]) == 20
    assert c.offset == 21


def test_flagged_declines_keep_the_base_path(small_segments):
    c = _cache()
    cap.flag_head_segments([c])
    # offset < seg_min: one token still appends through the base path
    c.update_and_fetch(_kv(1, 0), _kv(1, 1000))
    assert c.offset == 1 and c._seg_t == 0
    # a wide append (> seg_rows_max): the base path returns plain arrays
    got = c.update_and_fetch(_kv(4, 1), _kv(4, 1001))
    assert not hasattr(got[0], "dense") and got[0].shape[2] == 5
    assert c.offset == 5 and c._seg_t == 0
    # past seg_min the tail takes over again
    _fill(c, 12)  # 12 wide: declined, base; offset 17 >= seg_min=16
    got = c.update_and_fetch(_kv(1, 17), _kv(1, 1017))
    assert c._seg_t == 1 and _dense(got[0]).shape[2] == 18


def test_flagged_trim_cuts_the_tail_without_a_merge(small_segments):
    # the commit-on-accept: _sync's cut of the entries past the landed position is
    # an O(1) tail trim while they sit in the tail (the patched trim).
    c = _cache()
    _fill(c, 20)
    cap.flag_head_segments([c])
    for i in range(4):
        c.update_and_fetch(_kv(1, 20 + i), _kv(1, 1020 + i))
    assert c._seg_t == 4 and c.offset == 24
    c.trim(2)
    assert c._seg_t == 2 and c.offset == 22
    k, v = _logical(c)
    assert k.shape[2] == 22 and int(k[0, 0, 21, 0]) == 21
    assert int(v[0, 0, 21, 0]) == 1021


def test_flagged_head_cycle_is_bit_identical_to_the_plain_path(small_segments):
    # the guarantee the lever rests on: the same append/trim cycle on two identical
    # caches — one flagged, one not — keeps the logical rows bit-identical at every
    # step. Drafts (the head's outputs) are speed-only; the wiring must not move them.
    flagged = _cache()
    cap.flag_head_segments([flagged])
    plain = _cache()
    _fill(flagged, 20)
    _fill(plain, 20)
    nxt = 20
    for step in range(24):
        n = 1 + step % 2  # one-token draft appends and two-token window appends
        gf = flagged.update_and_fetch(_kv(n, nxt), _kv(n, 1000 + nxt))
        gp = plain.update_and_fetch(_kv(n, nxt), _kv(n, 1000 + nxt))
        kf, vf = _dense(gf[0]), _dense(gf[1])
        kp, vp = _dense(gp[0]), _dense(gp[1])
        assert kf.shape == kp.shape and vf.shape == vp.shape
        assert mx.array_equal(kf.view(mx.uint8), kp.view(mx.uint8))
        assert mx.array_equal(vf.view(mx.uint8), vp.view(mx.uint8))
        if step % 5 == 3:  # _sync: the chain entries past the landed position are cut
            flagged.trim(1)
            plain.trim(1)
        nxt += n
    k, v = _logical(flagged)
    kp, vp = _logical(plain)
    assert k.shape == kp.shape
    assert mx.array_equal(k.view(mx.uint8), kp.view(mx.uint8))
    assert mx.array_equal(v.view(mx.uint8), vp.view(mx.uint8))
    assert flagged.offset == plain.offset


@pytest.mark.parametrize(
    "arch,two_part", [("applegpu_g13px", False), ("applegpu_g17s", True)]
)
def test_a_capped_gpu_never_hands_out_a_two_part_kv(
    small_segments, monkeypatch, arch, two_part
):
    """M1 / M2 do not install the strided kernels nor their dispatcher, so a long row must stay one array (R3-FORWARD F13).
    Every producer of segments goes through ``update_segments``, the head's flagged cache included."""
    from yunshu_engine.kernels import gpu_probe

    caps = gpu_probe.build_caps(
        {"architecture": arch, "device_name": "Apple GPU"},
        os_version="26.2",
        mlx_version="0.32.4",
        metallib_nax=True,
    )
    monkeypatch.setattr(gpu_probe, "caps", lambda: caps)
    c = _cache()
    _fill(c, 32)  # past the (patched) segment threshold
    got = cap.update_segments(c, _kv(1, 32), _kv(1, 1032))
    assert (got is not None) is two_part
    flagged = cap.flag_head_segments([_cache()])[0]
    _fill(flagged, 32)
    k, _ = flagged.update_and_fetch(_kv(1, 32), _kv(1, 1032))
    assert isinstance(k, mx.array) is not two_part
