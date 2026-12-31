"""SSD-tier prefetch: the files of a disk prefix hit are read off the MLX thread and a job waits for them only while
other rows decode (SPEC-32 redirect B)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from yunshu_engine import apc_prefetch
from yunshu_engine.batch_runner import BatchRunner


def _wait(pred, timeout=5.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def test_warm_files_reads_everything_and_survives_a_vanished_file(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(apc_prefetch, "looks_resident", lambda p: False)
    a = tmp_path / "a.bin"
    a.write_bytes(b"x" * (apc_prefetch.READ_BLOCK + 123))
    assert apc_prefetch.warm_files([a, tmp_path / "gone.bin"]) == a.stat().st_size


def test_ready_is_false_until_the_read_finishes_then_true(tmp_path, monkeypatch):
    gate = threading.Event()
    read = []

    def slow(files, **kwargs):
        gate.wait(5)
        read.append(tuple(files))
        kwargs["progress"](7)
        return 7

    monkeypatch.setattr(apc_prefetch, "warm_files", slow)
    p = apc_prefetch.DiskPrefetcher()
    files = [tmp_path / "f"]
    files[0].write_bytes(b"x" * 7)
    assert p.ready(files) is False  # started
    assert p.ready(files) is False  # still reading: no second read
    gate.set()
    assert _wait(lambda: p.ready(files))
    assert read == [tuple(files)] and p.started == 1
    p.shutdown()


def test_a_stale_prefetch_reads_again(tmp_path, monkeypatch):
    def read(files, **kwargs):
        kwargs["progress"](1)
        return 1

    monkeypatch.setattr(apc_prefetch, "warm_files", read)
    p = apc_prefetch.DiskPrefetcher(ttl=0.0)
    files = [tmp_path / "f"]
    files[0].write_bytes(b"x")
    p.ready(files)
    assert _wait(lambda: p.finished == 1)
    assert (
        p.ready(files) is False
    )  # ttl 0: the finished read is stale, a new one starts
    assert _wait(lambda: p.started == 2)
    p.shutdown()


def _stub(ready, running_driver=True):
    calls = []

    class Manager:
        def prefetch_ready(self, ids, salts, memo=None):
            calls.append((tuple(ids), tuple(salts)))
            return ready

    driver = SimpleNamespace(
        apc_salt=lambda extra, drafting, ngram: extra + int(drafting)
    )
    return SimpleNamespace(
        apc_manager=Manager(),
        driver=driver,
        _driver_extra_hash=lambda job: 10,
    ), calls


def _job():
    return SimpleNamespace(
        priority=0, cache_plan=None, ids=[1, 2, 3], ngram=False, __dict__={}
    )


_job_obj = _job


def test_job_waits_while_the_read_is_pending_even_when_nothing_decodes(monkeypatch):
    from yunshu_engine import settings

    monkeypatch.setattr(settings, "get", lambda k, *a, **kw: True)
    runner, calls = _stub(ready=False)
    job = _job_obj()
    assert BatchRunner._disk_prefetch_wait(runner, job, [object()]) is True
    assert calls and calls[0][1] == (11, 10)
    # SPEC-65c Q1: an empty batch is no longer a reason to admit at once -- production 12-20's
    # 4-14 s whole-restore blocks were exactly the lone admissions this refusal let through.
    # The lone job is held while the prefetch thread reads (off the MLX thread); the slice
    # loop stays alive through the held job and arrivals interleave.
    assert BatchRunner._disk_prefetch_wait(runner, _job_obj(), []) is True
    # the read finished
    runner2, _ = _stub(ready=True)
    assert BatchRunner._disk_prefetch_wait(runner2, _job_obj(), [object()]) is False


def test_budget_refusal_skips_the_restore_ticket(monkeypatch):
    from yunshu_engine import settings

    monkeypatch.setattr(settings, "get", lambda k, *a, **kw: True)
    runner, _ = _stub(ready=True)

    def refuse(ids, salts, memo=None):
        memo["bypass"] = True
        return True

    runner.apc_manager.prefetch_ready = refuse
    job = _job_obj()
    assert not BatchRunner._disk_prefetch_wait(runner, job, [])
    assert job.__dict__["_prefetch_bypass"]
    assert not BatchRunner._restore_wait(runner, job, [])


def test_a_failing_check_admits(monkeypatch):
    from yunshu_engine import settings

    monkeypatch.setattr(settings, "get", lambda k, *a, **kw: True)
    runner, _ = _stub(ready=False)

    def boom(ids, salts, memo=None):
        raise RuntimeError("index gone")

    runner.apc_manager.prefetch_ready = boom
    assert BatchRunner._disk_prefetch_wait(runner, _job_obj(), [object()]) is False


def test_manager_names_the_disk_files_and_prefetches_them_before_the_lookup(tmp_path):
    from mlx_vlm.apc import _sequence_hash

    from yunshu_engine.apc_manager import SpillDiskStore, YunshuAPCManager

    block = 16
    disk = SpillDiskStore(tmp_path, namespace="pf", num_workers=1, max_bytes=1 << 30)
    mgr = YunshuAPCManager(
        num_blocks=64, block_size=block, disk=disk, overrides={"memory_max_gb": 1}
    )
    from tests.unit.test_apc_disk_hardening import _cache

    tokens = tuple(range(1, 129))
    key = _sequence_hash(tokens, 0, block)
    layers = _cache(128)
    assert disk.write_now(key, tokens, 0, layers, True)
    disk.flush()
    prompt = tokens + (999, 998)
    files = mgr.disk_hit_files(prompt, 0)
    assert len(files) == 1 and files[0].exists()
    assert mgr.disk_hit_files(prompt, 12345) == []  # another namespace salt: no hit
    disk.observe_prefill(5000, 5.0)
    memo = {}
    assert mgr.prefetch_ready(prompt, [12345, 0], min_bytes=1, memo=memo) is False
    assert memo["compute_s"] == 0.128
    pf = mgr.__dict__["_prefetcher"]
    assert _wait(lambda: pf.finished == 1)
    assert mgr.prefetch_ready(prompt, [0], min_bytes=1) is True
    assert (
        mgr.prefetch_ready(prompt, [0]) is True
    )  # below the size floor: nothing to wait for
    pf.shutdown()


def test_the_hold_asks_for_the_plain_namespace_unless_ngram_is_requested(monkeypatch):
    """job.ngram is a bool: ``is not None`` named the ':ngram' namespace for every job and no checkpoint ever matched."""
    from yunshu_engine import settings

    monkeypatch.setattr(settings, "get", lambda k, *a, **kw: True)
    seen = []
    runner, _ = _stub(ready=True)
    runner.driver.apc_salt = lambda extra, drafting, ngram: seen.append(ngram) or 1
    BatchRunner._disk_prefetch_wait(runner, _job_obj(), [object()])
    assert seen and not any(seen)
    seen.clear()
    job = _job_obj()
    job.ngram = True
    BatchRunner._disk_prefetch_wait(runner, job, [object()])
    assert set(seen) == {False, True}


def test_a_resident_file_is_not_read_again(tmp_path):
    a = tmp_path / "a.bin"
    a.write_bytes(b"x" * (3 << 20))
    assert apc_prefetch.looks_resident(a)  # just written: served from the page cache
    assert apc_prefetch.warm_files([a]) == 0
    assert not apc_prefetch.looks_resident(tmp_path / "gone.bin")


def test_a_slow_file_is_read(tmp_path, monkeypatch):
    a = tmp_path / "a.bin"
    a.write_bytes(b"x" * (3 << 20))
    monkeypatch.setattr(
        apc_prefetch, "RESIDENT_LATENCY_S", 0.0
    )  # every read counts as slow
    assert not apc_prefetch.looks_resident(a)
    assert apc_prefetch.warm_files([a]) == a.stat().st_size


def test_lookup_phase_timer_accumulates_only_inside_a_lookup():
    from yunshu_engine import apc_manager as am

    with am._phase("x"):  # no lookup scope: nothing recorded, nothing raised
        pass
    acc: dict = {}
    token = am._LOOKUP_PHASES.set(acc)
    try:
        with am._phase("pad"):
            time.sleep(0.01)
        with am._phase("pad"):
            pass
    finally:
        am._LOOKUP_PHASES.reset(token)
    assert acc["pad"] >= 0.009 and set(acc) == {"pad"}


def test_a_waiting_job_searches_the_index_once(tmp_path, monkeypatch):
    """B-062: every poll between two decode steps converted the prompt and searched the index again."""
    from yunshu_engine.apc_manager import YunshuAPCManager as APCManager

    files = [tmp_path / "f"]
    files[0].write_bytes(b"x" * 10)
    searched = []

    class Prefetcher:
        answers = iter([False, False, True])

        def ready(self, f, **kwargs):
            assert list(f) == files
            return next(self.answers)

    manager = APCManager.__new__(APCManager)
    manager.__dict__["_prefetcher"] = Prefetcher()
    monkeypatch.setattr(
        type(manager),
        "disk_hit_files",
        lambda self, ids, extra: searched.append(extra) or files,
        raising=False,
    )
    manager.disk = SimpleNamespace(prefill_tps=1000)
    monkeypatch.setattr(type(manager), "probe_exact_length", lambda *a, **kw: 0)
    monkeypatch.setattr(type(manager), "_disk_hit", lambda *a: (("hit", 2), files[0]))
    memo: dict = {}
    answers = [
        manager.prefetch_ready([1, 2, 3], [7], min_bytes=1, memo=memo) for _ in range(3)
    ]
    assert answers == [False, False, True] and searched == [7]


def test_fake_disk_rates_and_stall():
    total = 3870 << 20
    for mib_s, worthwhile in [(60, False), (600, True), (5120, True)]:
        state = apc_prefetch.ReadProgress(total)
        state.begin(10.0)
        for i in range(1, 61):
            state.deliver(
                min(total - state.delivered, int(mib_s * (1 << 20) / 20)), 10 + i / 20
            )
        assert state.worth_waiting(13.1, 15.3) is worthwhile
        if state.delivered < total:
            assert state.worth_waiting(
                14.1, 15.3
            )  # short pause costs less than the hit
            assert not state.worth_waiting(17.0, 15.3)
    queued = apc_prefetch.ReadProgress(total)
    assert queued.worth_waiting(1000, 50)
    queued.begin(1000)
    assert queued.worth_waiting(1003, 50)
    assert not queued.worth_waiting(1010.1, 50)


def test_cancel_is_bounded_and_shared_read_has_leases(tmp_path, monkeypatch):
    entered = threading.Event()
    proceed = threading.Event()
    reads = []

    def slow(files, *, cancel, progress):
        entered.set()
        proceed.wait(5)
        reads.append(not cancel.is_set())
        if not cancel.is_set():
            progress(4)
        return 4

    monkeypatch.setattr(apc_prefetch, "warm_files", slow)
    path = tmp_path / "f"
    path.write_bytes(b"data")
    a, b = {"files": [path]}, {"files": [path]}
    p = apc_prefetch.DiskPrefetcher()
    try:
        assert not p.ready([path], owner=a, compute_s=10)
        assert entered.wait(5)
        assert not p.ready([path], owner=b, compute_s=10)
        assert p.started == 1
        p.release(a)
        assert not p._progress[(path,)].cancel.is_set()
        p.release(b)
        assert p._progress[(path,)].cancel.is_set()
        proceed.set()
        assert _wait(lambda: p.finished == 1)
        assert reads == [False]
    finally:
        proceed.set()
        p.shutdown()


def test_cancel_during_actual_read_stops_before_next_block(tmp_path, monkeypatch):
    monkeypatch.setattr(apc_prefetch, "looks_resident", lambda p: False)
    path = tmp_path / "f"
    path.write_bytes(b"x" * (3 * apc_prefetch.READ_BLOCK))
    cancel = threading.Event()
    assert (
        apc_prefetch.warm_files([path], cancel=cancel, progress=lambda n: cancel.set())
        == apc_prefetch.READ_BLOCK
    )


def test_admission_of_ram_request_is_independent_of_ssd_wait(monkeypatch):
    from yunshu_engine import settings

    monkeypatch.setattr(settings, "get", lambda *a: True)
    runner, _ = _stub(ready=False)

    def ready(ids, salts, memo=None):
        return ids[0] == 99

    runner.apc_manager.prefetch_ready = ready
    slow = _job_obj()
    ram = _job_obj()
    ram.ids = [99, 100]
    assert BatchRunner._disk_prefetch_wait(runner, slow, [])
    assert not BatchRunner._disk_prefetch_wait(runner, ram, [])


def test_budget_abandonment_does_not_restart_the_same_read(tmp_path, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(apc_prefetch, "warm_files", lambda *a, **kw: gate.wait(5) or 0)
    now = [10.0]
    monkeypatch.setattr(apc_prefetch.time, "perf_counter", lambda: now[0])
    path = tmp_path / "f"
    path.write_bytes(b"x")
    owner = {"files": [path]}
    p = apc_prefetch.DiskPrefetcher()
    try:
        assert not p.ready([path], owner=owner, compute_s=100)
        assert _wait(lambda: p._progress[(path,)].started is not None)
        now[0] = 30.1
        assert p.ready([path], owner=owner, compute_s=100)
        assert owner["bypass"]
        other = {"files": [path]}
        assert p.ready([path], owner=other, compute_s=100)
        assert other["bypass"] and p.started == 1
    finally:
        gate.set()
        p.shutdown()


def test_ram_only_lookup_keeps_shorter_ram_hit_and_never_loads_ssd(
    tmp_path, monkeypatch
):
    from mlx_vlm.apc import _sequence_hash

    from tests.unit.test_apc_disk_hardening import _cache
    from yunshu_engine.apc_manager import SpillDiskStore, YunshuAPCManager, ram_only

    disk = SpillDiskStore(
        tmp_path, namespace="ram-only", num_workers=1, max_bytes=1 << 30
    )
    mgr = YunshuAPCManager(
        num_blocks=64, block_size=16, disk=disk, overrides={"memory_max_gb": 1}
    )
    tokens = tuple(range(1, 129))
    assert disk.write_now(_sequence_hash(tokens, 0, 16), tokens, 0, _cache(128), True)
    disk.flush()
    mgr.store_exact_cache(tokens[:64], _cache(64), extra_hash=0)
    loads = []
    original = disk.load_exact_cache

    def load(*args, **kwargs):
        loads.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(disk, "load_exact_cache", load)
    with ram_only():
        cache, n = mgr.lookup_exact_cache(tokens + (999,), extra_hash=0)
        assert n == 64 and cache is not None
        assert mgr.restore_begin(tokens + (999,), [0], min_bytes=1) is None
    assert not loads
    assert disk.find_exact_prefix(tokens + (999,), extra_hash=0) is not None
    disk.close()


def test_failed_or_short_read_admits_with_ram_only(tmp_path, monkeypatch):
    for raises in (True, False):

        def read(*args, **kwargs):
            if raises:
                raise OSError("disk unavailable")
            kwargs["progress"](1)
            return 1

        monkeypatch.setattr(apc_prefetch, "warm_files", read)
        path = tmp_path / "f"
        path.write_bytes(b"data")
        owner = {"files": [path]}
        p = apc_prefetch.DiskPrefetcher()
        try:
            assert not p.ready([path], owner=owner, compute_s=10)
            assert _wait(lambda: p.finished == 1)
            assert p.ready([path], owner=owner, compute_s=10)
            assert owner["bypass"] and p.started == 1
        finally:
            p.shutdown()


def test_scheduler_admits_ram_request_while_ssd_request_remains_queued(monkeypatch):
    from tests.unit.test_admission_hold_order import _job as queued_job
    from yunshu_engine import settings

    monkeypatch.setattr(settings, "get", lambda *a: True)
    r = object.__new__(BatchRunner)
    slow, ram = queued_job("ssd"), queued_job("ram")
    for job, ids in [(slow, [1, 2]), (ram, [99, 100])]:
        job.ids, job.cache_plan, job.ngram = ids, None, False
        job.queued = time.perf_counter()
    r._lock = threading.Lock()
    r._pending = [slow, ram]
    r._driver_jobs = {}
    r._prefix_producers = []
    r._vocab_owner = None
    r.ledger = SimpleNamespace(note_interactive_grant=lambda n: None)
    r.inflight = lambda: 2
    r.driver = SimpleNamespace(apc_salt=lambda *a: 0)
    r.apc_manager = SimpleNamespace(prefetch_ready=lambda ids, *a, **kw: ids[0] == 99)
    r._driver_extra_hash = lambda j: 0
    r._memory_wait = lambda *a: False
    r._prefix_wait = lambda j: False
    r._restore_wait = lambda *a: False
    r._track_prefix_producer = lambda j: None
    admitted = []
    r._admit = lambda job, alone: admitted.append(job.name)
    r._shed_under_pressure = r._step_restore = lambda *a: None
    r._after_slice = lambda resubmit: None
    r._drive_slice_body(False)
    assert admitted == ["ram"]
    assert [j.name for j in r._pending] == ["ssd"]


def test_failed_flight_keeps_blocked_sibling_until_it_stops(tmp_path, monkeypatch):
    gate = threading.Event()
    entered = threading.Event()
    now = [10.0]
    monkeypatch.setattr(apc_prefetch.time, "perf_counter", lambda: now[0])
    files = [tmp_path / "blocked", tmp_path / "fail"]
    for path in files:
        path.write_bytes(b"x")

    def read(paths, **kwargs):
        if paths[0].name == "blocked":
            entered.set()
            gate.wait(5)
            return 0
        assert entered.wait(5)
        raise OSError("failed sibling")

    monkeypatch.setattr(apc_prefetch, "warm_files", read)
    p = apc_prefetch.DiskPrefetcher(ttl=1)
    owner = {"files": files}
    try:
        assert not p.ready(files, owner=owner, compute_s=100)
        assert entered.wait(5)
        # Use a real synchronization primitive; the product clock is intentionally frozen.
        assert p._progress[tuple(files)].cancel.wait(5)
        now[0] = 100.0  # past every completed-flight TTL
        assert p.ready(files, owner=owner, compute_s=100)
        assert owner["bypass"] and p.started == 1
        assert not p._jobs[tuple(files)][0].done()
    finally:
        gate.set()
        p.shutdown()


def test_cancelled_hash_read_can_retry_immediately(tmp_path, monkeypatch):
    entered, proceed = threading.Event(), threading.Event()
    calls = []

    def damaged(path, *, cancel, progress, strict):
        calls.append(path)
        if len(calls) == 1:
            entered.set()
            assert proceed.wait(5)
            assert cancel.is_set()
            raise InterruptedError("cancelled hash")
        progress(path.stat().st_size)
        return None

    monkeypatch.setattr(apc_prefetch.apc_chunks, "damaged", damaged)
    path = tmp_path / "f"
    path.write_bytes(b"data")
    p = apc_prefetch.DiskPrefetcher(discard=lambda *a: None)
    owner = {"files": [path]}
    try:
        assert not p.ready([path], owner=owner, compute_s=50)
        assert entered.wait(5)
        p.release(owner)
        proceed.set()
        assert _wait(lambda: p._jobs[(path,)][0].done())
        assert not p._progress[(path,)].failed
        next_owner = {"files": [path]}
        assert not p.ready([path], owner=next_owner, compute_s=50)
        assert _wait(lambda: p._jobs[(path,)][0].done())
        assert p.ready([path], owner=next_owner, compute_s=50)
        assert not next_owner.get("bypass")
        assert len(calls) == 2
    finally:
        proceed.set()
        p.shutdown()


def test_first_request_uses_tiered_cost_model_prior(tmp_path, monkeypatch):
    from yunshu_engine.apc_manager import YunshuAPCManager
    from yunshu_engine.apc_storage import DEFAULT_PREFILL_TPS

    manager = YunshuAPCManager.__new__(YunshuAPCManager)
    path = tmp_path / "f"
    path.write_bytes(b"data")
    monkeypatch.setattr(YunshuAPCManager, "disk_hit_files", lambda *a: [path])
    monkeypatch.setattr(YunshuAPCManager, "probe_exact_length", lambda *a, **kw: 128)
    monkeypatch.setattr(
        YunshuAPCManager, "_disk_hit", lambda *a: (("hit", 300128), path)
    )
    manager.disk = SimpleNamespace(prefill_tps=0)
    manager._prefetcher = SimpleNamespace(ready=lambda *a, **kw: False)
    memo = {}
    assert not manager.prefetch_ready(range(300130), [0], min_bytes=1, memo=memo)
    assert memo["compute_s"] == 300000 / DEFAULT_PREFILL_TPS == 200


def _simulate_read(
    *,
    mib_s=600,
    pause_at=None,
    pause_s=0,
    fall=False,
    queued_s=0,
    compute_s=50,
    wake=False,
    stopped=False,
):
    """Fake disk, 50 ms clock ticks, 8 GiB; return measured decision and oracle."""
    total = 8192 * (1 << 20)
    state = apc_prefetch.ReadProgress(total)
    step = 0.05
    tick = 0
    pause_start = None
    completion = None
    decision = None
    while tick < 20000:
        now = tick * step
        tick += 1
        if now < queued_s:
            assert state.worth_waiting(now, compute_s)
            continue
        state.begin(queued_s)
        active = now - queued_s
        rate = 20 if wake and active <= 1 else mib_s
        if fall:
            rate = 3e9 / (1 << 20) if active <= 2.4 else 5
        if stopped:
            rate = 0
        if (
            pause_at is not None
            and state.delivered >= total * pause_at
            and pause_start is None
        ):
            pause_start = state.last_delivery
        paused = pause_start is not None and now - pause_start < pause_s - 1e-9
        if not paused and rate:
            state.deliver(
                min(total - state.delivered, int(rate * (1 << 20) * step)), now
            )
        if decision is None:
            if state.delivered >= total:
                completion = now
                decision = (now, True)
                break
            if not state.worth_waiting(now, compute_s):
                decision = (now, False)
                # Continue the fake disk to learn the oracle's completion time.
        if state.delivered >= total:
            completion = now
            break
        if stopped and decision is not None:
            break
    assert decision is not None
    wait, hit = decision
    best = min(compute_s, completion if completion is not None else float("inf"))
    actual = wait + (0 if hit else compute_s)
    assert actual <= 1.3 * best + 3, (wait, hit, actual, best)
    return wait, hit, best, actual


def test_fake_clock_comparison_table():
    cases = [
        (f"{rate:g} MiB/s", {"mib_s": rate})
        for rate in (5e9 / (1 << 20), 600, 300, 150, 59)
    ]
    cases += [
        (f"pause {pause}s at {at:.0%}", {"pause_at": at, "pause_s": pause})
        for at in (0.1, 0.88)
        for pause in (1, 3, 10)
    ]
    cases += [
        ("3 GB/s -> 5 MiB/s", {"fall": True}),
        ("first request (prior 200s)", {"mib_s": 600, "compute_s": 200}),
        ("wake 20 MiB/s -> 3 GB/s", {"mib_s": 3e9 / (1 << 20), "wake": True}),
        ("stopped at start", {"stopped": True}),
    ]
    cases += [
        (f"four conversations #{i + 1}", {"queued_s": 13.7 if i >= 2 else 0})
        for i in range(4)
    ]
    for label, kwargs in cases:
        wait, hit, best, actual = _simulate_read(**kwargs)
        print(
            f"{label} | {wait:.2f} | {'hit' if hit else 'compute'} | {best:.2f} | {actual:.2f}"
        )


def test_four_queued_conversations_start_their_own_disk_clock(tmp_path, monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    lock = threading.Lock()
    active = []
    now = [10.0]
    monkeypatch.setattr(apc_prefetch.time, "perf_counter", lambda: now[0])

    def read(files, *, cancel, progress):
        with lock:
            active.append(files[0])
            if len(active) == 2:
                entered.set()
        assert gate.wait(5)
        if not cancel.is_set():
            progress(4)
        return 4

    monkeypatch.setattr(apc_prefetch, "warm_files", read)
    paths = [tmp_path / str(i) for i in range(4)]
    owners = [{"files": [path]} for path in paths]
    p = apc_prefetch.DiskPrefetcher()
    try:
        for path, owner in zip(paths, owners, strict=True):
            path.write_bytes(b"data")
            assert not p.ready([path], owner=owner, compute_s=50)
        assert entered.wait(5)
        now[0] = 14
        for path, owner in zip(paths, owners, strict=True):
            assert not p.ready([path], owner=owner, compute_s=50)
            assert not owner.get("bypass")
        assert p._progress[(paths[2],)].started is None
        assert p._progress[(paths[3],)].started is None
        gate.set()
        assert _wait(lambda: p.finished == 4)
        assert all(
            p.ready([path], owner=owner, compute_s=50)
            for path, owner in zip(paths, owners, strict=True)
        )
    finally:
        gate.set()
        p.shutdown()


def test_memory_pause_retains_read_lease_until_admission_ends(tmp_path, monkeypatch):
    entered, gate = threading.Event(), threading.Event()

    def read(files, *, cancel, progress):
        entered.set()
        assert gate.wait(5)
        if not cancel.is_set():
            progress(4)
        return 4

    monkeypatch.setattr(apc_prefetch, "warm_files", read)
    path = tmp_path / "f"
    path.write_bytes(b"data")
    p = apc_prefetch.DiskPrefetcher()
    owner = {"files": [path]}
    job = SimpleNamespace(_prefetch_memo=owner)
    released = []
    job._restore_ticket = SimpleNamespace(release=lambda: released.append(True))
    runner = object.__new__(BatchRunner)
    runner.apc_manager = SimpleNamespace(_prefetcher=p)
    runner.driver = None  # the slice asks it whether a live talk has a step due
    try:
        assert not p.ready([path], owner=owner, compute_s=50)
        assert entered.wait(5)
        # Exercise the real admission branch behind an aged memory blocker.
        from tests.unit.test_admission_hold_order import _job as queued_job
        from yunshu_engine.serving.work_scheduler import AGING_S

        blocker = queued_job("big", held_for=AGING_S + 1)
        waiting = queued_job("ssd")
        waiting._prefetch_memo = owner
        waiting._restore_ticket = job._restore_ticket
        for row in (blocker, waiting):
            row.queued = time.perf_counter()
        runner._lock = threading.Lock()
        runner._pending = [blocker, waiting]
        runner._driver_jobs = {}
        runner._prefix_producers = []
        runner._vocab_owner = None
        runner.inflight = lambda: 2
        runner._memory_wait = lambda *a: True
        runner._keep_restore_source = lambda *a: None
        runner._prefix_wait = lambda *a: False
        runner._shed_under_pressure = runner._step_restore = lambda *a: None
        runner._after_slice = lambda *a: None
        monkeypatch.setattr(BatchRunner, "_fits_beside", lambda *a: False)
        runner._drive_slice_body(False)
        assert waiting in runner._pending
        assert waiting.stats.queue_reason == "memory"
        assert released == [True]
        assert not p._progress[(path,)].cancel.is_set()
        assert not p.ready([path], owner=owner, compute_s=50)
        assert not owner.get("bypass")
        runner._restore_release(job)
        assert p._progress[(path,)].cancel.is_set()
    finally:
        gate.set()
        p.shutdown()


def test_manager_close_joins_all_its_prefetch_threads(tmp_path, monkeypatch):
    from yunshu_engine.apc_manager import SpillDiskStore, YunshuAPCManager

    before = set(threading.enumerate())
    entered = threading.Event()

    def read(files, *, cancel, progress):
        entered.set()
        assert cancel.wait(5)
        raise InterruptedError("manager closed")

    monkeypatch.setattr(apc_prefetch, "warm_files", read)
    disk = SpillDiskStore(
        tmp_path / "cache", namespace="close", num_workers=1, max_bytes=1 << 30
    )
    manager = YunshuAPCManager(
        num_blocks=64, block_size=16, disk=disk, overrides={"memory_max_gb": 1}
    )
    p = manager._prefetcher = apc_prefetch.DiskPrefetcher()
    paths = [tmp_path / str(i) for i in range(4)]
    try:
        for path in paths:
            path.write_bytes(b"data")
            assert not p.ready([path], owner={"files": [path]}, compute_s=50)
        assert entered.wait(5)
        threads = [
            t
            for t in threading.enumerate()
            if t not in before and t.name.startswith("apc-prefetch")
        ]
        assert len(threads) >= 2
        manager.close()
        assert not any(t.is_alive() for t in threads)
        assert not [
            t
            for t in threading.enumerate()
            if t not in before and t.name.startswith("apc-prefetch")
        ]
        owner = {"files": [paths[0]]}
        assert p.ready([paths[0]], owner=owner, compute_s=50)
        assert owner["bypass"]
    finally:
        p.shutdown()
        disk.close()


def test_recent_rate_sees_slowdown_with_real_four_mib_delivery_cadence():
    state = apc_prefetch.ReadProgress(8192 << 20)
    state.begin(100)
    # First 2.4 s at 3 GB/s, then one 4 MiB read every 0.8 s.
    for tick in range(1, 49):
        state.deliver(int(3e9 * 0.05), 100 + tick * 0.05)
    assert state.worth_waiting(102.4, 50)
    stopped = None
    for tick in range(49, 241):
        now = 100 + tick * 0.05
        if (tick - 48) % 16 == 0:
            state.deliver(4 << 20, now)
        if not state.worth_waiting(now, 50):
            stopped = now - 100
            break
    assert stopped is not None and stopped < 11


def test_total_wait_bounds_queue_and_perpetual_slow_block_calibration():
    queued = apc_prefetch.ReadProgress(8192 << 20, requested=100.0)
    assert queued.worth_waiting(107.99, 5)
    assert not queued.worth_waiting(108.0, 5)
    # A new lease on the same flight gets its own total budget.
    assert queued.worth_waiting(108.0, 5, requested=107.0)
    slow = apc_prefetch.ReadProgress(8192 << 20, requested=100.0)
    slow.begin(100.0)
    decision = None
    for tick in range(1, 1101):
        now = 100 + tick * 0.05
        if tick % 54 == 0:  # 4 MiB / 2.7 s, every block used to restart calibration
            slow.deliver(4 << 20, now)
        if not slow.worth_waiting(now, 50):
            decision = now - 100
            break
    assert decision is not None and decision <= 53


def test_queued_flight_expires_without_starting_a_second_read(tmp_path, monkeypatch):
    gate, entered = threading.Event(), threading.Event()
    now = [100.0]
    monkeypatch.setattr(apc_prefetch.time, "perf_counter", lambda: now[0])

    def read(files, *, cancel, progress):
        entered.set()
        assert gate.wait(5)
        return 0

    monkeypatch.setattr(apc_prefetch, "warm_files", read)
    p = apc_prefetch.DiskPrefetcher()
    owners = []
    try:
        for i in range(3):
            path = tmp_path / str(i)
            path.write_bytes(b"data")
            owner = {"files": [path]}
            owners.append(owner)
            assert not p.ready([path], owner=owner, compute_s=5)
        assert entered.wait(5)
        state = p._progress[tuple(owners[-1]["files"])]
        assert state.started is None
        now[0] = 108.0
        assert p.ready(owners[-1]["files"], owner=owners[-1], compute_s=5)
        assert owners[-1]["bypass"] and state.cancel.is_set()
        assert p.started == 3
    finally:
        gate.set()
        p.shutdown()


def test_shutdown_bounds_hung_disk_and_cancels_queued_work(
    tmp_path, monkeypatch, caplog
):
    entered, gate = threading.Event(), threading.Event()
    monkeypatch.setattr(apc_prefetch, "CLOSE_WAIT_S", 0.1)

    def hung(files, **kwargs):
        entered.set()
        assert gate.wait(5)
        return 0

    monkeypatch.setattr(apc_prefetch, "warm_files", hung)
    p = apc_prefetch.DiskPrefetcher()
    threads = [*p._coordinators.threads, *p._pool.threads]
    try:
        for i in range(10):
            path = tmp_path / str(i)
            path.write_bytes(b"data")
            assert not p.ready([path])
        assert entered.wait(5)
        start = time.monotonic()
        p.shutdown()
        assert time.monotonic() - start < 0.5
        assert all(t.daemon for t in threads)
        alive = [t for t in threads if t.is_alive()]
        assert alive
        assert all(t.name in caplog.text for t in alive)
        assert all(state.cancel.is_set() for state in p._progress.values())
        # New work is refused even while a previous kernel read remains blocked.
        owner = {}
        assert p.ready([path], owner=owner) and owner["bypass"]
    finally:
        gate.set()
        for t in threads:
            t.join(5)
    assert not any(t.is_alive() for t in threads)


def _profile_result(segments, compute_s, queued_s=0.0):
    """Piecewise MiB/s disk, exact oracle, 50 ms clock and whole 4 MiB delivery."""
    import math

    total = 8192
    left, completion = total, queued_s
    for duration, rate in segments:
        if rate and left / rate <= duration:
            completion += left / rate
            break
        left -= duration * rate
        completion += duration
    else:
        completion = math.inf
    state = apc_prefetch.ReadProgress(total << 20, requested=0.0)
    received = 0.0
    segment = 0
    boundary = queued_s + segments[0][0]
    for tick in range(math.ceil((compute_s + 3) / 0.05) + 2):
        now = tick * 0.05
        if now >= queued_s:
            state.begin(queued_s)
            # Integrate precisely across a boundary within the clock tick.
            cursor = max(queued_s, now - 0.05)
            while cursor < now - 1e-9:
                end = min(boundary, now)
                received += max(0, end - cursor) * segments[segment][1]
                cursor = end
                if cursor >= boundary - 1e-9:
                    segment += 1
                    boundary += segments[segment][0]
            delivered = min(total, int(received / 4) * 4)
            if delivered > state.delivered / (1 << 20):
                state.deliver((delivered << 20) - state.delivered, now)
        hit = state.delivered >= state.total
        if hit or not state.worth_waiting(now, compute_s):
            actual = now + (0 if hit else compute_s)
            best = min(compute_s, completion)
            assert now <= compute_s + 3.05
            return now, hit, actual, best, completion
    raise AssertionError("unbounded read")


def test_slow_start_calibration_scales_with_saved_prefill():
    result = _profile_result([(3.0, 30), (float("inf"), 600)], 300)
    waited, hit, actual, best, _ = result
    assert hit and waited < 17 and actual <= 1.3 * best + 3


def test_seeded_thousand_disk_profiles():
    """Audit the oracle rule, including unpredictable future rate changes.

    A causal reader cannot guarantee a clairvoyant oracle's bound for every
    possible disk. Each exception must have an explicit future transition or
    be the finite rate-window response to that transition, and stays bounded.
    """
    import random
    from collections import Counter

    rng = random.Random(139146)
    violations = []
    kinds = Counter()
    for index in range(1000):
        compute = rng.uniform(10, 300)
        kind = ("steady", "wake", "fall", "pause", "queue")[index % 5]
        rate = rng.choice((59, 150, 300, 600, 5e9 / (1 << 20)))
        change = rng.uniform(0.1, compute * 0.6)
        queued = 0.0
        if kind == "steady":
            segments = [(float("inf"), rate)]
        elif kind == "wake":
            segments = [(change, rng.choice((0, 1.5, 5, 30))), (float("inf"), rate)]
        elif kind == "fall":
            segments = [(change, rate), (float("inf"), rng.choice((0, 1.5, 5, 30)))]
        elif kind == "pause":
            segments = [
                (rng.uniform(0.1, 0.9) * 8192 / rate, rate),
                (change, 0),
                (float("inf"), rate),
            ]
        else:
            queued = change
            segments = [(float("inf"), rate)]
        wait, hit, actual, best, completion = _profile_result(segments, compute, queued)
        if actual > 1.3 * best + 3 + 0.05:
            # Steady reads must always meet the oracle rule. Variable profiles
            # are reported, not silently counted as meeting it.
            assert kind != "steady"
            kinds[kind] += 1
            violations.append(
                (
                    actual / (1.3 * best + 3),
                    index,
                    kind,
                    compute,
                    queued,
                    segments,
                    wait,
                    hit,
                    actual,
                    best,
                    completion,
                )
            )
    print(
        f"seed 139146: {1000 - len(violations)}/1000 meet 1.3*best+3; exceptions {dict(kinds)}"
    )
    for row in sorted(violations, reverse=True):
        print(f"oracle exception: {row}")


def test_seeded_thousand_short_slow_starts_meet_oracle_bound():
    import random

    rng = random.Random(139003)
    for _ in range(1000):
        compute = rng.uniform(10, 300)
        startup = rng.uniform(0, 3)
        initial = rng.choice((0, 1.5, 5, 30))
        rate = rng.choice((59, 150, 300, 600, 5e9 / (1 << 20)))
        result = _profile_result([(startup, initial), (float("inf"), rate)], compute)
        wait, hit, actual, best, _ = result
        assert actual <= 1.3 * best + 3 + 0.05, (
            startup,
            initial,
            rate,
            compute,
            wait,
            hit,
            actual,
            best,
        )
    print("seed 139003: 1000/1000 short slow starts meet 1.3*best+3")


def test_a_disk_that_wakes_up_is_measured_from_its_first_byte():
    """H151: first byte after 8 s, then 600 MiB/s, 8 GiB, 50 s of prefill at stake: given up at 10 s, 60 s in all."""
    state = apc_prefetch.ReadProgress(8192 << 20, requested=100.0)
    state.begin(100.0)
    now = 100.0
    while state.delivered < state.total:
        now += 0.05
        if now > 108.0:
            state.deliver(min(state.total - state.delivered, 30 << 20), now)
        assert state.worth_waiting(now, 50), now
    assert now - 100 < 22
