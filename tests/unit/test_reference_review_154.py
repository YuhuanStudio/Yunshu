"""Independent SPEC-154 review: real cells, ownership, room, and failure boundaries.

The three review findings now run without xfail markers. Real cache cells are
used; model loading is stubbed, and GPU/production resources are unused.
"""

from __future__ import annotations

import asyncio
import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from mlx_vlm.apc import _clone_prompt_cache_for_apc, _sequence_hash

from tests.support import cache_cells as cells
from tests.support.apc_manager_support import _coordinator, _mgr
from tests.support.qsa_segments import install_reader
from yunshu_engine import apc_manager as am
from yunshu_engine import apc_reference as ref
from yunshu_engine import batch_runner as br
from yunshu_engine import engagement, settings
from yunshu_engine import model_manager as mm
from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity as cap
from yunshu_engine.engine import Engine
from yunshu_engine.memory_admission import ESTIMATE_MARGIN, HostMemory, MemoryGate
from yunshu_engine.memory_ledger import MemoryLedger
from yunshu_engine.round_driver import driver as rd
from yunshu_engine.round_driver.recovery import Recovery

N = cells.N
ROOM = 40
IDS = list(range(N + ROOM + 2))
GIB = 1 << 30


def count(name):
    return engagement.snapshot().get(name, {}).get("count", 0)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    settings.set_override("YUNSHU_APC_REFERENCE_MIN_GB", 4)
    monkeypatch.setattr(ref, "TIP_REFERENCE_MIN_BYTES", 1280)
    monkeypatch.setattr(rd, "REFERENCE_HEADROOM_TOKENS", ROOM)
    install_reader(monkeypatch)
    installed = getattr(
        cap._language().QSAKVCache.__dict__.get("update_indexer"),
        "_yunshu_index_capacity",
        False,
    )
    cap.install()
    yield
    if not installed:
        cap.uninstall()
    settings.clear_overrides()


def driver(slot=True):
    d = rd.RoundDriver.__new__(rd.RoundDriver)
    d.layer = SimpleNamespace(
        caps=SimpleNamespace(slot_decode=slot), apc_view=lambda cache: cache
    )
    d._republishes = lambda: slot
    return d


def row(manager, cache, heads=None):
    r = rd._Row(rd.Request(IDS[: N + 8], 8, handle=object()), cache, heads)
    r.apc, r.ckpts = _coordinator(manager), [N // 2, N]
    return r


def publish(manager, kind="kv", *, heads=False):
    d = driver()
    r = row(manager, cells.make(kind), cells.make("hybrid") if heads else None)
    before = count("apc_reference_capture")
    assert d._reference_capture(r, N)
    assert count("apc_reference_capture") == before + 1
    d._republish_reference(r, r.cache)
    key = _sequence_hash(tuple(IDS[:N]), 0, 16)
    assert r.reference_point is None and key in manager._exact_cache
    return d, r, key


@pytest.fixture
def queued(tmp_path, monkeypatch):
    """A real SSD writer holds this checkpoint while both requests append."""
    monkeypatch.setenv("APC_DISK_MIN_FREE_RAM_GB", "0")
    gate = threading.Event()
    disk = am.SpillDiskStore(tmp_path / "apc", namespace="review154", num_workers=1)
    disk.queue_max_bytes = 1 << 30
    real = am.SpillDiskStore._write_payload_impl

    def paused(self, shard_id, block_hashes, payload):
        if threading.current_thread().name.startswith("apc-disk-"):
            assert gate.wait(30)
        return real(self, shard_id, block_hashes, payload)

    monkeypatch.setattr(am.SpillDiskStore, "_write_payload_impl", paused)
    manager = am.YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        disk=disk,
        overrides={"memory_max_gb": 1},
        persist_on_store=True,
    )
    manager._memory_headroom = lambda: 64 << 30
    assert disk.write_now(123456789, tuple([-9] * N), 0, cells.make("kv"))
    yield manager, disk, gate
    gate.set()
    disk.close()


@pytest.mark.parametrize("kind", ["kv", "qsa", "hybrid", "hybrid-qsa"])
@pytest.mark.parametrize("heads", [False, True], ids=["target", "mtp"])
def test_reference_holders_survive_each_other(queued, kind, heads):
    manager, disk, gate = queued
    _, _, key = publish(manager, kind, heads=heads)
    entry = manager._exact_cache[key].prompt_cache
    # A standing reply and an older-turn branch have independently restored cells.
    standing = _clone_prompt_cache_for_apc(entry, min_capacity_tokens=N + ROOM)
    older = _clone_prompt_cache_for_apc(entry, min_capacity_tokens=N + ROOM)
    assert standing is not None and older is not None
    _coordinator(manager).offer_standing(IDS[:N], standing)
    before = count("apc_lookup_adopted")
    adopted = manager._try_adopt_exact_entry(IDS[: N + 8], (), {}, N)
    assert adopted is not None and key not in manager._exact_cache
    assert count("apc_lookup_adopted") == before + 1
    assert manager._try_adopt_exact_entry(IDS[: N + 8], (), {}, N) is None
    # The second arrival cannot also adopt: it restores from the queued writer.
    hit = disk.serveable_prefix_write(IDS[: N + 8], 0, 0, N + 7)
    assert hit is not None and hit[0] == N
    second, n, _ = manager._apply_inflight_serve(hit, IDS[: N + 8])
    assert second is not None and n == N
    frozen_writer = cells.contents(hit[1])
    holders = [adopted[0], second, standing, older]
    for at, cache in enumerate(holders):
        before = [cells.contents(c) for c in holders]
        control = cells.isolated(cache)
        cells.decode(cache, 100 + at * 100)
        cells.decode(control, 100 + at * 100)
        assert cells.contents(cache) == cells.contents(control)
        for other, c in enumerate(holders):
            if other != at:
                assert cells.contents(c) == before[other]
        assert cells.contents(hit[1]) == frozen_writer
    # Run serialization itself, then compare every surviving holder again.
    before = [cells.contents(c) for c in holders]
    gate.set()
    disk.flush()
    loaded = disk.load_exact_cache(key)
    assert loaded is not None and cells.contents(loaded[2]) == frozen_writer
    assert [cells.contents(c) for c in holders] == before


def test_two_arrivals_can_only_adopt_one_checkpoint(queued, monkeypatch):
    manager, disk, _ = queued
    _, _, key = publish(manager, "hybrid-qsa", heads=True)
    meeting = threading.Barrier(2)
    original = manager._queue_before_adoption

    def meet(k):
        assert meeting.wait(10) in (0, 1)
        return original(k)

    monkeypatch.setattr(manager, "_queue_before_adoption", meet)
    before = count("apc_lookup_adopted")
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [
            workers.submit(manager._try_adopt_exact_entry, IDS[: N + 8], (), {}, N)
            for _ in range(2)
        ]
        results = [f.result(15) for f in futures]
    winners = [got for got in results if got is not None]
    assert len(winners) == 1 and key not in manager._exact_cache
    assert count("apc_lookup_adopted") == before + 1
    hit = disk.serveable_prefix_write(IDS[: N + 8], 0, 0, N + 7)
    assert hit is not None
    loser, n, _ = manager._apply_inflight_serve(hit, IDS[: N + 8])
    assert loser is not None and n == N
    before = cells.contents(loser)
    cells.decode(winners[0][0], 500)
    assert cells.contents(loser) == before


@pytest.mark.parametrize("kind", ["ring", "ring-wrapped"])
def test_rotating_cells_explicitly_decline_reference(kind):
    d, manager = driver(), _mgr()
    r = row(manager, cells.make(kind))
    before = count("apc_reference_capture")
    assert not d._reference_capture(r, N)
    assert r.reference_point is None
    assert count("apc_reference_capture") == before
    assert not ref.all_ready(r.cache)


@pytest.mark.parametrize(
    "extra,adopts", [(ROOM - 1, True), (ROOM, True), (ROOM + 1, False)]
)
def test_room_boundary(extra, adopts):
    manager = _mgr()
    _, _, key = publish(manager)
    cell = manager._exact_cache[key].prompt_cache[0]
    assert cell.keys.shape[-2] == N + ROOM
    before = count("apc_lookup_adopted")
    got = manager._try_adopt_exact_entry(IDS[: N + extra], (), {}, N)
    assert (got is not None) is adopts
    assert count("apc_lookup_adopted") == before + int(adopts)
    if got is not None:
        expected = cells.isolated(got[0])
        for c in got[0]:
            cells.decode_step(c, 99, t=extra)
        for c in expected:
            cells.decode_step(c, 99, t=extra)
        assert cells.contents(got[0]) == cells.contents(expected)
    else:
        assert key in manager._exact_cache
        restored, n = manager.lookup_exact_cache(IDS[: N + extra])
        assert restored is not None and n == N


def prepare_join(d, r):
    d.rows, d._pending_join, d._pending_heads = [r], [r], {}
    d.head, d._writing = None, nullcontext
    slots = []

    def join(rows):
        slots.extend(cells.isolated(rows[0].cache))
        rows[0].cache = rows[0].mtp_cache = None

    d.batch = SimpleNamespace(join=join, arrays=lambda: [], rows=[])
    return slots


def test_padding_really_occurs_after_slot_copy(monkeypatch):
    manager, d = _mgr(), driver()
    r = row(manager, cells.make("hybrid"))
    calls = []
    pad = rd._padded_rows

    def padded(a, allowance):
        calls.append(a.nbytes)
        assert r.cache is None and slots
        return pad(a, allowance)

    monkeypatch.setattr(rd, "_padded_rows", padded)
    assert d._reference_capture(r, N)
    assert not calls
    slots = prepare_join(d, r)
    d._finish_join()
    assert len(calls) == 2
    assert manager._exact_cache


@pytest.mark.parametrize("kind", ["kv", "qsa", "hybrid", "hybrid-qsa"])
@pytest.mark.parametrize("exit", ["cancel", "client-gone", "unload", "fault"])
def test_cancel_between_first_token_and_join_restores_adopted_tip(
    monkeypatch, kind, exit
):
    manager = _mgr()
    d, _, key = publish(manager, kind, heads=True)
    got = manager._try_adopt_exact_entry(IDS[: N + 8], (), {}, N)
    assert got is not None
    target = [c for c in got[0] if not getattr(c, "_yunshu_apc_head", False)]
    heads = [c for c in got[0] if getattr(c, "_yunshu_apc_head", False)]
    expected = cells.contents(got[0])
    r = row(manager, target, heads)
    d._keep_adopted_tip(r, N)
    assert r.reference_point[4] == "join"
    # Prefill replaces recurrent/indexer/head state and appends beyond the tip.
    cells.decode(r.cache + r.mtp_cache, 400)
    assert d._reference_capture(r, N + 1, restored=True)
    prepare_join(d, r)
    d.recovery = Recovery(d)
    d._deferred_apcs, d._lazy_ids = [], {}
    d.dflash = d.copy_rows = d.finish_hook = None
    d._half_written = False
    monkeypatch.setattr(d, "_drop_ahead", lambda gone: None)
    if exit in ("cancel", "client-gone"):
        run = runner(manager)
        job = SimpleNamespace(
            cancel_event=threading.Event(),
            abandoned=exit == "client-gone",
            driver=d,
            stats=SimpleNamespace(finish_reason=None),
            priority=0,
        )
        if exit == "cancel":
            job.cancel_event.set()
        r.req.handle = job
        run.driver, run._driver_jobs = d, {id(job): job}
        run._emit = lambda *args: None
        run._cleanup_step = lambda *args: None
        run._step_driver()
    elif exit == "unload":
        run = runner(manager)
        job = SimpleNamespace(driver=d)
        r.req.handle = job
        run.driver, run._driver_jobs = d, {id(job): job}
        run._lock = threading.Lock()
        run._emit = lambda *args: None
        run.fail_active()
    else:
        r.faulted = True  # a host-side terminal, not a failed device command
        d.remove(r.req.handle)
    assert not d.rows and not d._pending_join
    assert manager.holds_exact(IDS[:N], 0), key
    restored = manager._exact_cache[key].prompt_cache
    assert cells.contents(restored) == expected
    control = cells.isolated(restored)
    cells.decode(restored, 600)
    cells.decode(control, 600)
    assert cells.contents(restored) == cells.contents(control)


@pytest.mark.parametrize("kind", ["kv", "qsa", "hybrid", "hybrid-qsa"])
@pytest.mark.parametrize("after_copy", [False, True])
@pytest.mark.parametrize(
    "error", [MemoryError("join allocation refused"), ValueError("join host error")]
)
def test_join_error_returns_adopted_sources_before_recovery(
    monkeypatch, kind, after_copy, error
):
    manager = _mgr()
    d, _, key = publish(manager, kind, heads=True)
    got = manager._try_adopt_exact_entry(IDS[: N + 8], (), {}, N)
    target = [c for c in got[0] if not getattr(c, "_yunshu_apc_head", False)]
    heads = [c for c in got[0] if getattr(c, "_yunshu_apc_head", False)]
    expected = cells.contents(got[0])
    r = row(manager, target, heads)
    d._keep_adopted_tip(r, N)
    cells.decode(r.cache + r.mtp_cache, 400)
    slots = prepare_join(d, r)
    join = d.batch.join

    def bad_join(rows):
        if after_copy:
            join(rows)
        raise error

    d.batch.join = bad_join
    with pytest.raises(type(error), match=str(error)):
        d._finish_join()
    assert manager.holds_exact(IDS[:N], 0)
    entry = manager._exact_cache[key].prompt_cache
    assert cells.contents(entry) == expected
    if slots:
        cells.decode(slots, 600)
        assert cells.contents(entry) == expected
    restored, n = manager.lookup_exact_cache(IDS[: N + 8])
    assert n == N
    control = cells.isolated(restored)
    cells.decode(restored, 700)
    cells.decode(control, 700)
    assert cells.contents(restored) == cells.contents(control)


def test_successful_join_releases_the_adopted_snapshot():
    manager = _mgr()
    d, _, _ = publish(manager, "hybrid-qsa")
    got = manager._try_adopt_exact_entry(IDS[: N + 8], (), {}, N)
    r = row(manager, got[0])
    d._keep_adopted_tip(r, N)
    prepare_join(d, r)
    d._finish_join()
    assert r.adopted_point is r.reference_point is None


def test_failed_join_command_does_not_publish_untrusted_sources():
    manager = _mgr()
    d, _, _ = publish(manager, "hybrid-qsa")
    got = manager._try_adopt_exact_entry(IDS[: N + 8], (), {}, N)
    r = row(manager, got[0])
    d._keep_adopted_tip(r, N)
    prepare_join(d, r)

    def failed(rows):
        raise RuntimeError("[METAL] command buffer failed")

    d.batch.join = failed
    with pytest.raises(RuntimeError, match="command buffer failed"):
        d._finish_join()
    assert not manager._exact_cache


def test_failed_padding_does_not_abort_a_successfully_joined_row(monkeypatch):
    manager, d = _mgr(), driver()
    r = row(manager, cells.make("kv"))
    assert d._reference_capture(r, N)
    slots = prepare_join(d, r)

    def fail(*args):
        raise MemoryError("injected pad allocation failure")

    monkeypatch.setattr(rd, "_padded_rows", fail)
    d._finish_join()
    cells.decode(slots, 200)
    entry = next(iter(manager._exact_cache.values())).prompt_cache
    assert entry[0].keys.shape[-2] == entry[0].values.shape[-2] == N
    assert manager._try_adopt_exact_entry(IDS[: N + 8], (), {}, N) is None
    restored, n = manager.lookup_exact_cache(IDS[: N + 8])
    assert restored is not None and n == N


@pytest.mark.parametrize("kind", ["kv", "qsa", "hybrid", "hybrid-qsa"])
@pytest.mark.parametrize(
    "stage,fail_at",
    [("allocate", n) for n in (1, 2, 3, 4)] + [("evaluate", n) for n in (1, 2)],
)
def test_optional_room_refusal_keeps_pairs_and_decode_slots(
    monkeypatch, kind, fail_at, stage
):
    manager, d = _mgr(), driver()
    r = row(manager, cells.make(kind), cells.make("hybrid"))
    assert d._reference_capture(r, N)
    original = cells.contents(r.cache + r.mtp_cache)
    slots = prepare_join(d, r)
    pad, evaluate = rd._padded_rows, rd.mx.eval
    calls = 0
    armed = False

    def refused(*args):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise RuntimeError("[metal::malloc] injected allocation refusal")

    def padded(a, short):
        nonlocal armed
        armed = True
        if stage == "allocate":
            refused()
        return pad(a, short)

    def evaluated(*arrays):
        nonlocal armed
        was_armed, armed = armed, False
        if stage == "evaluate" and was_armed:
            refused()
        return evaluate(*arrays)

    monkeypatch.setattr(rd, "_padded_rows", padded)
    monkeypatch.setattr(rd.mx, "eval", evaluated)
    d._finish_join()
    assert calls >= fail_at
    assert r.cache is r.mtp_cache is None and not d._pending_join
    entry = next(iter(manager._exact_cache.values())).prompt_cache
    assert cells.contents(entry) == original
    for c in entry:
        if getattr(c, "keys", None) is not None:
            assert c.keys.shape == c.values.shape
    before = cells.contents(entry)
    control = cells.isolated(slots)
    cells.decode(slots, 200)
    cells.decode(control, 200)
    assert cells.contents(slots) == cells.contents(control)
    assert cells.contents(entry) == before


@pytest.mark.parametrize("where", ["padding", "slot-copy"])
def test_join_command_or_slot_copy_failure_still_escapes(monkeypatch, where):
    manager, d = _mgr(), driver()
    r = row(manager, cells.make("kv"))
    assert d._reference_capture(r, N)
    prepare_join(d, r)
    error = (
        RuntimeError("[METAL] command buffer failed: out of memory")
        if where == "padding"
        else MemoryError("slot copy allocation refused")
    )

    def fail(*args):
        raise error

    before = count("apc_reference_headroom_allocation_refused")
    if where == "padding":
        monkeypatch.setattr(rd, "_padded_rows", fail)
    else:
        d.batch.join = fail
    with pytest.raises(type(error), match=str(error).replace("[", r"\[")):
        d._finish_join()
    assert count("apc_reference_headroom_allocation_refused") == before


def test_small_tip_declines_when_host_cannot_pad():
    manager = _mgr()
    manager._memory_headroom = lambda: 0
    d = driver()
    r = row(manager, cells.make("kv"))
    assert not d._reference_capture(r, N)


def test_default_ssd_budget_never_selects_the_small_tip(monkeypatch):
    monkeypatch.setattr(ref, "TIP_REFERENCE_MIN_BYTES", 5 << 28)
    budget = int(am.auto_memory_gb(128 * GIB, 20 * GIB, ssd_tier=True) * GIB)
    assert budget == GIB
    for kv in (5 * GIB // 4, 2 * GIB, 4 * GIB - 1):
        assert not ref.wants_reference(kv, kv + GIB // 2, budget)
    assert ref.wants_reference(4 * GIB, 5 * GIB, budget)


@pytest.mark.parametrize("explicit", [False, True])
def test_unhealthy_ssd_respects_explicit_budget(monkeypatch, explicit):
    manager = _mgr()
    manager.memory_max_bytes = 1024
    if explicit:
        settings.set_override("YUNSHU_APC_MEMORY_GB", 1024 / GIB)
    manager._tier_unreliable = lambda size: True
    manager._memory_headroom = lambda: 64 * GIB
    monkeypatch.setattr(am, "total_memory_bytes", lambda: 128 * GIB)
    cell = cells.make("kv")
    assert sum(a.nbytes for a in (cell[0].keys, cell[0].values)) > 1024
    assert bool(manager.store_exact_cache(IDS[:N], cell)) is not explicit
    assert (manager.memory_max_bytes == 1024) is explicit


def runner(manager):
    r = br.BatchRunner.__new__(br.BatchRunner)
    r.driver = None  # "has work" and close() ask it
    r.apc_manager, r.memory_gate = manager, None
    r._driver_jobs, r._pending, r._ledger_owners = {}, [], []
    r._busy_token, r._idle_owner = "review", "review"
    r.ledger = MemoryLedger()
    return r


def test_standing_ledger_releases_actual_cells_without_a_second_charge():
    manager = _mgr()
    r = runner(manager)
    cache = cells.make("hybrid")
    group = SimpleNamespace(gen=SimpleNamespace(apc=_coordinator(manager)))
    job = SimpleNamespace(ids=IDS[:N], generated=[900], apc_salt=0)
    assert br._stage_standing(group, job, cache, copy=True)
    standing = manager._standing[1]
    refs = [weakref.ref(c) for c in standing]
    size = sum(a.nbytes for a in rd.cache_buffers(standing))
    del standing
    assert r.retained_reply_bytes() == size > 0
    assert r.handover_bytes() == r.committed_now() == 0
    r.ledger.register_source(
        "held_reply:review",
        "cache",
        r.retained_reply_bytes,
        evictable=True,
        reclaim=lambda want: r.release_held_decode(),
        order=2,
    )
    assert r.ledger.reclaim(1) == size
    gc.collect()
    assert all(w() is None for w in refs)
    assert r.retained_reply_bytes() == r.handover_bytes() == 0
    assert r.ledger.reclaim(1) == 0


def test_standing_and_pending_reply_are_both_counted_once():
    manager = _mgr()
    r = runner(manager)
    standing = cells.make("hybrid")
    pending = cells.make("hybrid")
    manager._standing = (tuple(IDS[:N]), standing, 0)
    r._decode_pending = (None, None, pending, None)
    size = sum(a.nbytes for a in rd.cache_buffers(standing + pending))
    assert r.retained_reply_bytes() == size
    r._decode_pending = (None, None, standing, None)
    size = sum(a.nbytes for a in rd.cache_buffers(standing))
    assert r.retained_reply_bytes() == size


def test_copied_standing_size_and_padding_traffic_are_linear():
    source = cells.make("kv")
    result = br._standing_copy(source, N)
    per_token = sum(a.nbytes for a in rd.cache_buffers(source)) // N
    assert (
        sum(a.nbytes for a in rd.cache_buffers(result))
        == (N + br.STANDING_ROOM) * per_token
    )
    # Scale the very same copy/pad geometry, without allocating tens of GiB.
    qwen4_kv_per_token = 20480
    tokens = 815_760
    logical = tokens * qwen4_kv_per_token
    copied_standing = (tokens + br.STANDING_ROOM) * qwen4_kv_per_token
    assert logical == 16_706_764_800
    assert copied_standing == 16_748_707_840
    assert copied_standing - logical == 41_943_040
    # mx.pad writes the WHOLE destination, not just the appended zero rows.
    written = (150_000 + 32768) * qwen4_kv_per_token
    assert written == 3_743_088_640
    assert 32768 * qwen4_kv_per_token == 671_088_640


def test_a_newer_reference_does_not_change_an_older_turn_branch():
    manager = _mgr()
    d, r, first_key = publish(manager, "hybrid-qsa", heads=True)
    first = manager._try_adopt_exact_entry(IDS[: N + 8], (), {}, N)
    assert first is not None
    old_branch = _clone_prompt_cache_for_apc(first[0], min_capacity_tokens=N + ROOM)
    assert old_branch is not None
    # The next turn advances both target and head caches, then publishes a new tip.
    for c in first[0]:
        cells.decode_step(c, 700, t=8)
    targets = [c for c in first[0] if not getattr(c, "_yunshu_apc_head", False)]
    heads = [c for c in first[0] if getattr(c, "_yunshu_apc_head", False)]
    r.cache, r.mtp_cache, r.ckpts = targets, heads, [N + 8]
    r.req.ids = IDS[: N + 16]
    assert d._reference_capture(r, N + 8)
    d._republish_reference(r, r.cache)
    newer = manager._try_adopt_exact_entry(r.req.ids, (), {}, N + 8)
    assert newer is not None and newer[1] != first_key
    old_before, new_before = cells.contents(old_branch), cells.contents(newer[0])
    cells.decode(newer[0], 800)
    assert cells.contents(old_branch) == old_before
    new_after = cells.contents(newer[0])
    cells.decode(old_branch, 900)
    assert cells.contents(newer[0]) == new_after != new_before


@pytest.mark.parametrize("first", ["manager", "runner"])
def test_unload_drops_standing_even_if_the_manager_is_still_rooted(first):
    manager = _mgr()
    r = runner(manager)
    manager._standing = (tuple(IDS[:N]), cells.make("kv"), 0)
    cell = weakref.ref(manager._standing[1][0])
    r.register_ledger_source(
        "held_reply:review",
        r.retained_reply_bytes,
        lambda want: r.release_held_decode(),
        order=2,
    )
    assert r.ledger.evictable_bytes() > 0
    with ThreadPoolExecutor(1, thread_name_prefix="mlx-review") as executor:

        def close():
            if first == "manager":
                manager.close()
            r.close()
            manager.close()
            r.close()  # every close is idempotent, with both objects still rooted

        executor.submit(close).result(10)
    gc.collect()
    assert cell() is None
    assert manager.__dict__.get("_standing") is None
    assert r.retained_reply_bytes() == r.ledger.evictable_bytes() == 0
    assert not r.ledger.snapshot()


def test_engine_unload_releases_reply_cells_and_ledger_on_mlx_thread():
    manager = _mgr()
    run = runner(manager)
    released, unregistered = [], []
    _coordinator(manager).offer_standing(IDS[:N], cells.make("hybrid-qsa"))
    refs = [
        weakref.ref(c, lambda ref: released.append(threading.current_thread().name))
        for c in manager._standing[1]
    ]
    run.register_ledger_source(
        "held_reply:review",
        run.retained_reply_bytes,
        lambda want: run.release_held_decode(),
        order=2,
    )
    run.register_committed_source("llm:review")
    original = run.ledger.unregister_source

    def unregister(owner):
        unregistered.append(threading.current_thread().name)
        original(owner)

    run.ledger.unregister_source = unregister
    run.ledger.register_source("other-model", "cache", lambda: 7, evictable=True)
    engine = Engine.__new__(Engine)
    with ThreadPoolExecutor(1, thread_name_prefix="mlx-review") as executor:
        engine._executor = executor
        engine._running = True
        engine._model = SimpleNamespace(language_model=SimpleNamespace())
        engine._apc_backend, engine._batch_runner = manager, run
        engine._text_prompt_cache = {}
        engine._family_hooks = lambda: SimpleNamespace(forget=lambda module: None)
        engine.has_active_requests = lambda: False
        engine._cleanup_temp_files = lambda: None
        asyncio.run(engine.stop())
        asyncio.run(engine.stop())
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert released and all(name.startswith("mlx-review") for name in released)
    assert unregistered and all(name.startswith("mlx-review") for name in unregistered)
    assert manager.__dict__.get("_standing") is None
    assert [s["owner"] for s in run.ledger.snapshot()] == ["other-model"]
    assert run.ledger.committed_bytes() == 0


@pytest.fixture(params=["kv", "qsa", "hybrid", "hybrid-qsa"])
def retained_reply(request, monkeypatch):
    """Real standing allocations; only the surrounding host memory is simulated."""
    manager = _mgr()
    run = runner(manager)
    run.driver = run._background_driver = None
    _coordinator(manager).offer_standing(IDS[:N], cells.make(request.param))
    refs = [weakref.ref(c) for c in manager._standing[1]]
    size = run.retained_reply_bytes()
    room = [0]

    def free():
        return room[0] - run.retained_reply_bytes()

    ledger = MemoryLedger(
        read=lambda: HostMemory(128 * GIB, 100 * GIB, 0),
        active_bytes=lambda: run.retained_reply_bytes(),
        working_set=lambda: 128 * GIB,
        submit=lambda fn: None,
    )
    monkeypatch.setattr(ledger, "ceiling_free", free)
    monkeypatch.setattr(ledger, "reclaimable_bytes", lambda: 0)
    run.ledger = ledger
    run.register_ledger_source(
        "held_reply:review",
        run.retained_reply_bytes,
        lambda want: run.release_held_decode(),
        order=2,
    )
    assert ledger.evictable_bytes() == size > 0
    yield run, size, refs, room
    ledger.close()


def test_large_prefill_reclaims_real_standing_before_judgment_refuses(retained_reply):
    run, size, refs, room = retained_reply
    gate = MemoryGate(
        kv_per_token=64,
        act_per_token=0,
        read=run.ledger._read,
        ceiling_free=run.ledger.ceiling_free,
    )
    gate.held_release = run.retained_reply_bytes  # production runner_build wiring
    run.memory_gate = gate
    job = br._Job(
        ids=[900] * 8192,
        max_tokens=8,
        greedy=True,
        sampling=None,
        use_draft=False,
        logprobs=False,
        top_logprobs=0,
        processors=[],
        prompt_kwargs=None,
        salt=None,
        seed=None,
        cancel_event=None,
        stats=br.RunStats(),
    )
    need = int(gate.estimate(len(job.ids), job.max_tokens) * (1 + ESTIMATE_MARGIN))
    room[0] = need + size // 2
    assert gate.available() < need <= gate.hard_free()
    assert gate.needs_held_release(
        job.mem_est or gate.estimate(len(job.ids), job.max_tokens)
    )
    before = count("memory_gate_failed")
    assert not run._memory_wait(job, [])
    assert count("memory_gate_failed") == before
    assert job.mem_est > 0 and job.stats.queue_reason is None
    assert all(ref() is None for ref in refs)
    assert run.retained_reply_bytes() == run.ledger.evictable_bytes() == 0
    assert gate.available() >= need and run.ledger.refusals == 0
    assert run.handover_bytes() == run.committed_now() == 0


def test_new_model_load_reclaims_real_standing_before_loading(
    retained_reply, monkeypatch
):
    run, size, refs, room = retained_reply
    room[0] = GIB + size // 2
    monkeypatch.setattr(mm, "get_ledger", lambda: run.ledger)
    manager = mm.ModelManager(max_memory_bytes=64 * GIB, kv_reserve_ratio=0)
    manager.register_model(
        "next-model",
        "/unused",
        estimated_bytes=GIB,
        model_type=mm.ModelType.EMBEDDING,
    )
    seen = []

    async def load(entry, config):
        assert all(ref() is None for ref in refs)
        assert run.ledger.ceiling_free() >= entry.estimated_bytes
        assert run.retained_reply_bytes() == run.ledger.evictable_bytes() == 0
        seen.append(entry.model_id)
        return SimpleNamespace(has_active_requests=lambda: False)

    monkeypatch.setattr(manager, "_create_and_load_engine", load)
    assert run.ledger.load_shortfall(GIB) > 0
    loaded = asyncio.run(manager.get_engine("next-model"))
    assert loaded is manager.get_entry("next-model").engine
    assert seen == ["next-model"] and run.ledger.refusals == 0


def test_prefill_chunk_reclaims_real_standing_when_host_room_shrinks(retained_reply):
    run, size, refs, room = retained_reply
    gate = MemoryGate(
        kv_per_token=64,
        act_per_token=0,
        workspace=(65536, 0),
        read=run.ledger._read,
        ceiling_free=run.ledger.ceiling_free,
    )
    gate.held_release = run.retained_reply_bytes
    run.memory_gate = gate
    r = row(run.apc_manager, [])
    need = int(gate.chunk_workspace(512, len(r.req.ids)) * (1 + ESTIMATE_MARGIN))
    room[0] = need + size // 2
    assert gate.available() < need
    assert run._chunk_refusal(r, 512) is None
    assert all(ref() is None for ref in refs)
    assert run.retained_reply_bytes() == run.ledger.evictable_bytes() == 0
    assert gate.available() >= need
