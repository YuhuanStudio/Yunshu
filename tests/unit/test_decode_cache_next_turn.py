"""YUNSHU_NEXT_TURN_PREFILL=decode (default, user 2026-11-02): the cache a reply was decoded into is
stored under prompt + the tokens it holds, so the follow-up prefills only its new message (turn-2 TTFT
0.6 s -> TensorFold / mlx-serve's ~0.1 s, which reuse the reply KV)."""

from types import SimpleNamespace

import pytest

from yunshu_engine import settings
from yunshu_engine.arch import registry
from yunshu_engine.batch_runner import BatchRunner, _Job
from yunshu_engine.round_driver.composed import ComposedLayer
from yunshu_engine.serving.work_scheduler import POLICY


class _KV:
    def __init__(self, offset):
        self.keys, self.values, self.offset = object(), object(), offset


class _Coord:
    def __init__(self):
        self.calls = []

    def store_decode_tail(self, tokens, caches, *, extra_hash=0):
        self.calls.append((list(tokens), extra_hash))
        return True


def _group(offset):
    """``(group, coordinator, caches)``: the reply's caches are handed to the store explicitly."""
    coord = _Coord()
    group = SimpleNamespace(gen=SimpleNamespace(apc=coord), jobs={})
    return group, coord, [_KV(offset), object()]


def _job(prompt, generated, salt=7):
    j = _Job.__new__(_Job)
    j.ids, j.generated, j.apc_salt = list(prompt), list(generated), salt
    return j


def test_the_reply_cache_is_stored_under_prompt_plus_held_tokens():
    group, coord, caches = _group(
        offset=6
    )  # 4 prompt + 2 of 3 reply tokens fed (the last one is pending)
    BatchRunner._store_decode_cache(
        group, _job([1, 2, 3, 4], [10, 11, 12]), caches=caches
    )
    assert coord.calls == [([1, 2, 3, 4, 10, 11], 7)]


def test_a_cache_holding_every_emitted_token_is_stored_whole():
    """A row that finished with a queued step has run its last emitted token too: all of it is valid."""
    group, coord, caches = _group(
        offset=7
    )  # 4 prompt + 3 reply tokens, the last one's K/V included
    BatchRunner._store_decode_cache(
        group, _job([1, 2, 3, 4], [10, 11, 12]), caches=caches
    )
    assert coord.calls == [([1, 2, 3, 4, 10, 11, 12], 7)]


def test_a_cache_that_disagrees_with_the_tokens_is_not_stored():
    for offset in (4, 9):  # no reply token held / more than were emitted
        group, coord, caches = _group(offset)
        BatchRunner._store_decode_cache(
            group, _job([1, 2, 3, 4], [10, 11, 12]), caches=caches
        )
        assert coord.calls == []


def test_decode_is_the_default_mode():
    assert settings.get("YUNSHU_NEXT_TURN_PREFILL") == "decode"


def test_emitted_tokens_are_recorded():
    import queue

    r = BatchRunner.__new__(BatchRunner)
    r._vocab_owner, r.gc_guard = None, None
    j = _job([1], [])
    j.terminal, j.out = False, queue.Queue()
    j.stats, j.first_delivery = SimpleNamespace(generated=0), None
    r._emit(j, (42, None))
    r._emit(j, (43, None))
    assert j.generated == [42, 43]


def test_the_lanes_batch_cache_counts_rows_past_its_left_padding():
    """The speculative lane's single-row BatchKVCache has an array offset; the rows it holds are
    _idx past the left padding (the first 27B check stored nothing: only int offsets were read)."""
    import numpy as np

    class _BatchKV:
        keys = object()
        offset = np.array([99])
        _idx = 7
        left_padding = np.array([1])

    coord = _Coord()
    group = SimpleNamespace(gen=SimpleNamespace(apc=coord), jobs={})
    BatchRunner._store_decode_cache(
        group, _job([1, 2, 3, 4], [10, 11, 12]), caches=[_BatchKV(), object()]
    )
    assert coord.calls == [([1, 2, 3, 4, 10, 11], 7)]


def _runner():
    import threading

    r = BatchRunner.__new__(BatchRunner)
    r._lock, r._pending, r._executor = threading.Lock(), [], None
    r.driver = r._background_driver = None
    return r


def test_the_store_waits_for_the_follow_up_not_for_a_resend(monkeypatch):
    """The copy into the APC (~45 ms at 8K) ran right after the reply, so the same prompt
    sent again waited for it (8K warm TTFT 20 -> 58 ms). Held until the follow-up's
    admission or an idle runner; a resend of the same prompt does not trigger it."""
    from yunshu_engine.blocks import window_store
    from yunshu_engine.kernels import buffer_cache

    offered = []
    monkeypatch.setattr(buffer_cache, "offer_restore_buffers", offered.append)
    monkeypatch.setattr(window_store, "take_decode_tail", lambda: None)
    stored = []
    monkeypatch.setattr(
        BatchRunner,
        "_store_decode_cache",
        staticmethod(
            lambda g, j, caches=None, window_tail=None, salt=None: stored.append(j)
        ),
    )
    r = _runner()
    group, _, _caches = _group(6)
    reply = _job([1, 2, 3, 4], [10, 11, 12])
    r._defer_decode_cache(group, reply, caches=["kv"])
    assert stored == [] and offered == []
    assert not r._decode_follows(_job([1, 2, 3, 4], []))  # the same prompt again
    assert r._decode_follows(_job([1, 2, 3, 4, 10, 11, 12, 99], []))
    r._flush_decode_cache_if_idle(r._decode_pending)
    assert stored == [reply] and offered == [["kv"]]
    # a newer reply stores an unflushed older one first (dropping it made the older
    # conversation's follow-up re-prefill only under concurrency: concurrent != solo)
    older = _job([5], [6])
    r._defer_decode_cache(group, older, caches=["kv"])
    newer = _job([7], [8])
    r._defer_decode_cache(group, newer, caches=["kv"])
    assert stored == [reply, older] and r._decode_pending_job() is newer
    r._flush_decode_cache()
    assert stored == [reply, older, newer]


def test_round_driver_last_finished_row_defers_its_reply_cache():
    """The round driver's rows never reach the runner's _finish: its hook holds the reply cache
    (the same deferred store), and the driver leaves the buffers to the store."""
    from yunshu_engine.round_driver.driver import RoundDriver

    coord = _Coord()
    row = SimpleNamespace(
        req=SimpleNamespace(
            ids=[1, 2, 3, 4],
            key_ids=None,
            handle=_job([1, 2, 3, 4], [10, 11, 12]),
            cache_store=True,
            use_apc=True,
            max_tokens=9,
        ),
        apc=coord,
        cache=[_KV(6), object()],
        context=[1, 2, 3, 4, 10, 11, 12],
        generated=3,
        salt=5,
        finished=True,
        faulted=False,
        broken=False,
        slot=None,
        hslot=None,
        drafting=False,
    )
    runner = _runner()
    drv = RoundDriver.__new__(RoundDriver)
    drv.layer = ComposedLayer(
        registry.adapter("qwen3_5"), None
    )  # the packed slot layer: no generic cut-out arm
    drv.batch = SimpleNamespace(packed_slot_rows=False)  # not the packed slot set
    drv.rows, drv.head, drv.dflash = [], None, None
    drv._lazy_ids, drv._pending_heads = {}, {}
    drv.finish_hook = runner._driver_store_decode
    drv.recovery = SimpleNamespace(room=0, late=None)
    drv._lazy_ids, drv._pending_heads = {}, {}
    drv._release([row])
    assert runner._decode_pending_job() is row.req.handle  # held, not stored yet
    assert coord.calls == []
    runner._flush_decode_cache()
    assert coord.calls == [([1, 2, 3, 4, 10, 11], 5)]  # the driver's own APC salt

    # a cancelled row (not finished) and a cache_store-off row hold nothing
    for tweak in ("finished", "cache_store"):
        r2 = SimpleNamespace(**row.__dict__)
        if tweak == "finished":
            r2.finished = False
        else:
            r2.req = SimpleNamespace(**{**row.req.__dict__, "cache_store": False})
        drv._release([r2])
        assert runner._decode_pending_job() is None


def test_driver_standing_handoff_preserves_row_salt_and_cache_ownership(monkeypatch):
    from mlx_vlm import apc

    from yunshu_engine.blocks import window_store
    from yunshu_engine.kernels import buffer_cache

    group, coord, _caches = _group(6)
    group.driver_salt = 5
    standing = []
    coord.offer_standing = lambda tokens, rows, **kw: standing.append(
        (list(tokens), rows, kw["extra_hash"])
    )
    rows = [object()]
    monkeypatch.setattr(apc, "snapshot_prompt_cache_row", lambda *a, **kw: rows)
    monkeypatch.setattr(window_store, "store_decode_window", lambda *a, **kw: True)
    offered = []
    monkeypatch.setattr(buffer_cache, "offer_restore_buffers", offered.append)
    runner = _runner()
    job = _job([1, 2, 3, 4], [10, 11, 12], salt=7)
    caches = [_KV(6)]
    runner._decode_pending = (group, job, caches, None)
    assert runner._stand_decode_cache()
    assert standing == [([1, 2, 3, 4, 10, 11], rows, 5)]
    assert runner._decode_pending_job() is None
    assert coord.calls == [] and offered == []


def test_int8_row_reply_cache_is_not_held_for_the_follow_up():
    """An int8 reply cache is never handed over (its follow-up decoded garbage on it): the follow-up
    re-prefills the reply from the bf16 prefix cache."""
    coord = _Coord()
    job = _job([1, 2, 3, 4], [10, 11, 12], salt=5)
    job.driver = SimpleNamespace(kv_format="int8", dflash=None)
    row = SimpleNamespace(
        req=SimpleNamespace(
            ids=[1, 2, 3, 4],
            key_ids=None,
            handle=job,
            cache_store=True,
            use_apc=True,
            max_tokens=9,
        ),
        apc=coord,
        cache=[_KV(6)],
        context=[1, 2, 3, 4, 10, 11, 12],
        generated=3,
        salt=5,
        finished=True,
        slot=None,
        hslot=None,
        drafting=False,
    )
    runner = _runner()
    assert runner._driver_store_decode(row) is False
    assert runner._decode_pending_job() is None
    job.driver = SimpleNamespace(kv_format="bf16", dflash=None)
    assert runner._driver_store_decode(row) is True


def test_a_failed_standing_handoff_releases_the_standing_slot_before_the_copy_path(
    monkeypatch,
):
    """The offer holds the live reply buffers; when a later step of the hand-over raises, the copy path
    pools those buffers, so the standing slot must be dropped (a restore into the pool would write into it)."""
    from mlx_vlm import apc

    from yunshu_engine import fallbacks
    from yunshu_engine.blocks import window_store

    group, coord, _caches = _group(6)
    group.driver_salt = 5
    standing = {"slot": None}
    coord.offer_standing = lambda tokens, rows, **kw: standing.update(slot=rows)
    coord.take_standing = lambda: standing.update(slot=None)
    monkeypatch.setattr(apc, "snapshot_prompt_cache_row", lambda *a, **kw: [object()])

    def boom(*a, **kw):
        raise RuntimeError("window store failed")

    monkeypatch.setattr(window_store, "store_decode_window", boom)
    runner = _runner()
    job = _job([1, 2, 3, 4], [10, 11, 12], salt=7)
    runner._decode_pending = (group, job, [_KV(6)], None)
    before = fallbacks.counts().get("apc_standing_failed", {}).get("count", 0)
    assert runner._stand_decode_cache() is False
    assert standing["slot"] is None  # not left pointing at buffers the copy path pools
    assert runner._decode_pending_job() is job  # still pending for the copy flush
    assert fallbacks.counts()["apc_standing_failed"]["count"] == before + 1


@pytest.mark.parametrize("priority", [0, POLICY.BACKGROUND_PRIORITY])
def test_a_background_reply_leaves_the_standing_slot_alone(monkeypatch, priority):
    """B-541: only a person's finishing reply clears the standing slot."""
    from yunshu_engine.blocks import window_store

    monkeypatch.setattr(window_store, "take_decode_tail", lambda: None)
    taken = []
    coord = SimpleNamespace(take_standing=lambda: taken.append(1))
    job = _job([1, 2], [3])
    job.priority = priority
    _runner()._defer_decode_cache(
        SimpleNamespace(gen=SimpleNamespace(apc=coord)), job, caches=[]
    )
    assert taken == ([] if priority == POLICY.BACKGROUND_PRIORITY else [1])


@pytest.mark.parametrize("priority", [0, POLICY.BACKGROUND_PRIORITY])
def test_a_stored_background_reply_is_not_put_in_the_standing_slot(
    monkeypatch, priority
):
    """B-541: a reply stored in an idle moment took the slot without asking whose it was."""
    from yunshu_engine import batch_runner
    from yunshu_engine.kernels import buffer_cache

    staged, pooled = [], []
    monkeypatch.setattr(batch_runner, "_standing_plan", lambda caches: "view")
    monkeypatch.setattr(
        batch_runner, "_stage_standing", lambda *a, **k: bool(staged.append(1)) or True
    )
    monkeypatch.setattr(buffer_cache, "offer_restore_buffers", pooled.append)
    runner = _runner()
    runner._store_decode_cache = lambda *a, **k: True
    runner.held_decode_bytes = lambda: 0
    job = _job([1, 2], [3])
    job.priority = priority
    runner._decode_pending = (SimpleNamespace(), job, [], None)
    runner._flush_decode_cache()
    background = priority == POLICY.BACKGROUND_PRIORITY
    assert (staged, len(pooled)) == (([], 1) if background else ([1], 0))
