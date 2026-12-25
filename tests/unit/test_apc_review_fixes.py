"""The Opus review's defects and test gaps on the SPEC-67 fixes (R2-MEMORY-REVIEW F1, F2 and items 1-4).

Real ``CacheList``, ``ArraysCache``, ``KVCache`` and MiniMax M3's composite cache; each wiring test fails when its line
is removed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import ArraysCache, CacheList, KVCache  # noqa: E402
from mlx_vlm.models.minimax_m3_vl.language import MiniMaxM3KVCache  # noqa: E402

from tests.support.apc_manager_support import _mgr  # noqa: E402
from tests.support.failed_step_support import no_recovery  # noqa: E402
from yunshu_engine.apc_manager import (  # noqa: E402
    SpillDiskStore,
    UnownedCacheError,
    _arrays_of,
    detach_for_writer,
    own_cache,
)
from yunshu_engine.batch_runner import BatchRunner, RunStats  # noqa: E402
from yunshu_engine.round_driver.driver import RoundDriver  # noqa: E402

N, CAP = 16, 32


def _kv(cap=CAP):
    kv = KVCache()
    kv.keys = mx.concatenate(
        [mx.ones((1, 2, N, 4)), mx.zeros((1, 2, cap - N, 4))], axis=2
    )
    kv.values = mx.array(kv.keys)
    kv.offset = N
    return kv


def _rec():
    rec = ArraysCache(2)
    rec.cache = [mx.ones((1, 4, 8)), mx.ones((1, 2, 3))]
    return rec


def _step(composite, mm):
    rec, kv = composite.caches
    rec[0] = mx.full((1, 4, 8), 5.0) + 0
    kv.keys[..., N : N + 4, :] = mx.full((1, 2, 4, 4), 9.0)
    kv.offset = N + 4
    mm.kv_cache.keys[..., N : N + 4, :] = mx.full((1, 2, 4, 4), 9.0)
    mm.offset = N + 4


def _assert_at_n(composite, mm):
    rec, kv = composite.caches
    assert float(rec.cache[0].max()) == 1.0
    assert kv.offset == N and float(kv.keys[..., : kv.offset, :].max()) == 1.0
    assert mm.offset == N and float(mm.kv_cache.keys[..., : mm.offset, :].max()) == 1.0


def _cells():
    mm = MiniMaxM3KVCache()
    mm.kv_cache = _kv()
    mm.index_offset = N
    cells = [CacheList(_rec(), _kv()), mm]
    mx.eval([a for c in cells for a in _arrays_of(c)])
    return cells


def test_composite_caches_are_owned_all_the_way_down():
    cells = _cells()
    held = detach_for_writer(cells)
    assert held[0].caches[0] is not cells[0].caches[0]
    assert held[0].caches[0].cache is not cells[0].caches[0].cache
    assert held[1].kv_cache is not cells[1].kv_cache
    _step(*cells)
    _assert_at_n(*held)


def test_the_arrays_inside_composites_are_found():
    cells = _cells()
    lazy = mx.ones((1, 2, 3)) * 2
    cells[0].caches[0].cache[0] = lazy
    assert any(a is lazy for a in _arrays_of(cells[0]))
    assert any(a is cells[1].kv_cache.keys for a in _arrays_of(cells[1]))


def test_an_unknown_cell_is_copied_for_the_writer_or_refused_never_shared():
    class Strange(KVCache):
        pass

    kv = _kv()
    odd = Strange()
    odd.keys, odd.values, odd.offset, odd.handle = kv.keys, kv.values, N, object()
    with pytest.raises(UnownedCacheError):
        own_cache(odd)
    m = _mgr()
    m.store_exact_cache(list(range(N)), [_kv()])
    key = next(iter(m._exact_cache))
    m._exact_cache[key].prompt_cache = [odd]
    assert m._try_adopt_exact_entry(tuple(range(N + 2)), (), {}, N) is None
    assert key in m._exact_cache  # the entry stays for the clone path


def test_adoption_of_a_composite_needs_spare_room_in_its_inner_cells():
    m = _mgr()
    tokens = tuple(range(N))
    short = CacheList(_rec(), _kv(cap=N))
    assert m.store_exact_cache(list(tokens), [short], _owned=True)
    assert m._try_adopt_exact_entry((*tokens, 1, 2), (), {}, N) is None


# --- F2: a failed step stores nothing ---------------------------------------------------------


@pytest.mark.parametrize("failed", [True, False])
def test_a_row_of_a_failed_step_keeps_no_point_and_no_cache(failed):
    released = []
    row = SimpleNamespace(
        req=SimpleNamespace(handle="h"),
        apc=None,
        cache=[1],
        mtp_cache=[2],
        reference_point="r",
        adopted_point="a",
        restore_point="s",
    )
    driver = SimpleNamespace(
        rows=[row],
        _deferred_apcs=[],
        _pending_join=[],
        recovery=no_recovery(),
        dflash=None,
        _drop_ahead=lambda gone: None,
        _release=lambda gone: released.extend(gone),
    )
    RoundDriver.remove(driver, "h", failed=failed)
    assert released == [row]
    if failed:
        assert (row.cache, row.adopted_point, row.reference_point) == (None, None, None)
    else:
        assert row.cache == [1] and row.adopted_point == "a"


# --- wiring: each fails when its line is removed ------------------------------------------------


def test_a_write_that_lands_before_the_enqueue_returns_leaves_no_payload(
    tmp_path, monkeypatch
):
    from mlx_vlm.apc import DiskBlockStore, _DiskExactCacheSnapshot

    disk = SpillDiskStore(tmp_path, namespace="m9", num_workers=1, max_bytes=1 << 30)
    try:

        def landed_at_once(self, shard_id, block_hashes, payload, **kw):
            with self._in_flight_lock:
                self._in_flight[int(block_hashes[0])] = None
            self._serve_pop(block_hashes)  # what _finish_write does
            return True

        monkeypatch.setattr(DiskBlockStore, "_enqueue_shard", landed_at_once)
        snap = _DiskExactCacheSnapshot(
            cache_hash=7,
            token_ids=(1, 2, 3),
            extra_hash=0,
            prompt_cache=[_kv()],
        )
        disk._enqueue_shard("s", [7], snap)
        assert 7 not in disk.__dict__["_serve"][1]
        with disk._in_flight_lock:
            disk._in_flight.clear()
    finally:
        disk.close()


def test_the_billing_probe_skips_a_tip_whose_write_is_pending():
    m = _mgr()
    tokens = tuple(range(N))
    assert m.store_exact_cache(list(tokens), [_kv()], _owned=True)
    key = next(iter(m._exact_cache))
    m._is_fresh_tip = lambda k: True
    assert m.adoptable_protected_prefix((*tokens, 1))[0] == N
    m._unpersisted[key] = None
    assert m.adoptable_protected_prefix((*tokens, 1)) == (0, 0)


def test_the_driver_accepts_an_adopted_hit_and_keeps_its_tip(monkeypatch):
    """Turn 2 of a real driver run restores turn 1's checkpoint: the driver must tell the manager it took the hit, and
    keep the tip when the manager says the entry was adopted."""
    from tests.support.driver_layers import layer_for
    from tests.support.round_driver_support import _tiny
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.kernels.ragged_attention import tile_ready
    from yunshu_engine.round_driver.driver import Request

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs M5-class tensor ops")
    lm, drafter = _tiny()
    mgr = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 256},
        prefill_stride=2048,
        prefill_alignment=64,
    )
    mgr._memory_headroom = lambda: 64 << 30
    accepted, kept = [], []
    monkeypatch.setattr(
        mgr, "accept_lookup", lambda n: accepted.append(n) or ("key", "entry")
    )
    d = RoundDriver(
        lm,
        layer=layer_for(lm),
        drafter=None,
        stop_tokens=set(),
        chunk=128,
        apc=mgr,
    )
    monkeypatch.setattr(d, "_keep_adopted_tip", lambda row, prefix: kept.append(prefix))
    doc = [(7 * i + 11) % 500 for i in range(600)]
    hits = []
    for turn in range(2):
        hits.append(d.add(Request(doc, 4, handle=turn)))
        while d.busy():
            d.step()
    assert hits[1] > 0
    assert accepted == [hits[1]] and kept == [hits[1]]


class _Driver:
    layer = object()
    can_draft = False
    apc = object()
    finish_hook = None

    def __init__(self, manager, adopts):
        self.manager, self.adopts = manager, adopts

    def add(self, req):
        if self.adopts:
            self.manager.adopted_tokens = 2
        return 0

    def planned_checkpoints(self, job):
        return None


@pytest.mark.parametrize(("adopts", "mem"), [(True, 60), (False, 100)])
def test_admission_settles_the_adoption_after_the_lookup(monkeypatch, adopts, mem):
    manager = SimpleNamespace(
        adopted_tokens=99,  # stale, from an earlier request: admission resets it
        register_console_request=lambda *a: None,
        release_console_request=lambda *a: None,
    )
    r = BatchRunner.__new__(BatchRunner)
    r.driver = _Driver(manager, adopts)
    r._background_driver = r.drafter = None
    r.apc_manager = manager
    r._driver_jobs = {}
    r._vocab_owner = None
    monkeypatch.setattr(r, "_media_request", lambda job: {}, raising=False)
    monkeypatch.setattr(r, "_driver_guide", lambda job: False, raising=False)
    monkeypatch.setattr(r, "_driver_extra_hash", lambda job: 0, raising=False)
    job = SimpleNamespace(
        ids=[1, 2, 3],
        max_tokens=8,
        sampling=None,
        processors=[],
        prompt_logprobs=None,
        adapter=None,
        speech_tap=None,
        logprobs=False,
        top_logprobs=0,
        allow_draft=False,
        ngram=False,
        guide=None,
        budget=None,
        cache_store=True,
        cache_plan=None,
        priority=0,
        use_apc=True,
        mem_est=60,
        adopt_saved=40,
        adopted_tokens=2,
        stats=RunStats(request_id="req-1"),
    )
    r._admit_driver(job, True)
    assert job.mem_est == mem
    assert job.adopted_tokens == (2 if adopts else 0)


@pytest.mark.parametrize("failed", [True, False])
@pytest.mark.parametrize("kind", ["dense", "packed"])
def test_a_finished_slot_row_of_a_failed_step_is_not_stored_by_the_real_release(
    monkeypatch, kind, failed
):
    """S1: the release cuts a finished slot row's cache back out of the shared slots and stores the reply, unless its step
    failed. The real driver and its slots; the row has just had its last token."""
    from tests.support import round_driver_dense_support as dense
    from tests.support.driver_layers import assert_no_row_state
    from yunshu_engine.round_driver.driver import Request

    ids, more = [4 + 7 * i % 50 for i in range(20)], {}
    if kind == "dense":
        model = dense.tiny_dense()
        driver = dense.make(model, dense_layer=True)
        features = model.get_input_embeddings(mx.array(ids)[None], None, mask=None)
        more["prompt_kwargs"] = features.to_dict()
    else:
        from tests.support.driver_layers import layer_for
        from tests.support.round_driver_support import _tiny
        from yunshu_engine.kernels.ragged_attention import tile_ready

        if not mx.metal.is_available() or not tile_ready():
            pytest.skip("needs M5-class tensor ops")
        lm, head = _tiny()
        driver = RoundDriver(
            lm, layer=layer_for(lm), drafter=head, stop_tokens=set(), chunk=16
        )
        assert driver.batch.packed_slot_rows
    driver.add(Request(ids, 24, handle="h", **more))
    while not (driver.batch.rows and driver.rows[0].generated >= 3):
        driver.step()
    row = driver.rows[0]
    assert row.slot is not None and not row.cache
    monkeypatch.setattr(
        row, "apc", SimpleNamespace(discard_deferred_checkpoints=lambda: None)
    )
    row.finished = True
    calls = []
    cut_out = driver.batch.cut_out
    monkeypatch.setattr(
        driver.batch, "cut_out", lambda r: calls.append("cut_out") or cut_out(r)
    )
    driver.finish_hook = lambda r: calls.append(r.n)
    n = row.n
    driver.remove("h", failed=failed)
    assert calls == ([] if failed else ["cut_out", n])
    assert_no_row_state(driver)
