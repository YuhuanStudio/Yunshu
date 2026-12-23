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

    def slow(files):
        gate.wait(5)
        read.append(tuple(files))
        return 7

    monkeypatch.setattr(apc_prefetch, "warm_files", slow)
    p = apc_prefetch.DiskPrefetcher()
    files = [tmp_path / "f"]
    assert p.ready(files) is False  # started
    assert p.ready(files) is False  # still reading: no second read
    gate.set()
    assert _wait(lambda: p.ready(files))
    assert read == [tuple(files)] and p.started == 1
    p.shutdown()


def test_a_stale_prefetch_reads_again(tmp_path, monkeypatch):
    monkeypatch.setattr(apc_prefetch, "warm_files", lambda files: 1)
    p = apc_prefetch.DiskPrefetcher(ttl=0.0)
    files = [tmp_path / "f"]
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
        PREFETCH_HOLD_S=BatchRunner.PREFETCH_HOLD_S,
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


def test_the_wait_is_bounded(monkeypatch):
    from yunshu_engine import settings

    monkeypatch.setattr(settings, "get", lambda k, *a, **kw: True)
    runner, _ = _stub(ready=False)
    job = _job_obj()
    assert BatchRunner._disk_prefetch_wait(runner, job, [object()]) is True
    job.__dict__["_prefetch_since"] -= BatchRunner.PREFETCH_HOLD_S + 1
    assert BatchRunner._disk_prefetch_wait(runner, job, [object()]) is False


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
    assert mgr.prefetch_ready(prompt, [12345, 0], min_bytes=1) is False  # read started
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

        def ready(self, f):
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
    memo: dict = {}
    answers = [
        manager.prefetch_ready([1, 2, 3], [7], min_bytes=1, memo=memo) for _ in range(3)
    ]
    assert answers == [False, False, True] and searched == [7]
