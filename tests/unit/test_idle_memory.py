"""Idle schedule that returns cycle garbage and the allocator pool once the runner drains."""

import threading
import time

import pytest

from tests.support.timing import wall_clock
from yunshu_engine import idle_memory
from yunshu_engine.idle_memory import IdleMemory


@pytest.fixture(autouse=True)
def _no_leaked_wired_hold():
    # The wired hold is process-global (hold_wired_for_generation, SPEC-49: generation raises
    # the limit for every model until an idle trim gives it back), and an engine-load test
    # earlier on this xdist worker can leave it raised — that engine's IdleMemory.close()
    # cancels the trimming timer before the release runs. A fresh instance starts as
    # held-or-global (self._held = held or wired_held), so the trim's release pass fires on a
    # limit this test never held and the beats list gets a "release" nobody asked for
    # (test_heartbeat_disabled_with_zero_period, gw7 of the 12-17 gate runs 1 and 5). Every
    # test here asserts on its own beats/log under the premise "nothing held" — establish it:
    # put the limit back before each test.
    if idle_memory.wired_held():
        idle_memory._release_wired()
    yield


def _wait(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def _make(busy_flag, log, collect_s=0.02, trim_s=0.06):
    return IdleMemory(
        lambda fn: fn(),
        lambda: busy_flag["busy"],
        collect_after_s=collect_s,
        trim_after_s=trim_s,
        collect=lambda: log.append("collect"),
        trim=lambda: log.append("trim"),
    )


def test_drain_collects_then_trims_in_order():
    log, busy = [], {"busy": False}
    idle = _make(busy, log)
    idle.drained()
    assert _wait(lambda: log == ["collect", "trim"])
    assert (idle.collections, idle.trims) == (1, 1)


def test_new_request_cancels_the_schedule():
    log, busy = [], {"busy": False}
    idle = _make(busy, log, collect_s=0.1, trim_s=0.2)
    idle.drained()
    idle.activity()
    time.sleep(0.35)
    assert log == []


def test_stage_skipped_while_runner_is_busy():
    log, busy = [], {"busy": True}
    idle = _make(busy, log)
    idle.drained()
    time.sleep(0.2)
    assert log == []  # busy at the first stage: nothing runs, the chain stops
    busy["busy"] = False
    idle.drained()
    assert _wait(lambda: log == ["collect", "trim"])


def test_trim_only_when_still_idle_after_collect():
    log, busy = [], {"busy": False}
    idle = _make(busy, log)

    def collect():
        log.append("collect")
        busy["busy"] = True  # a request slips in right after the collection

    idle._stages[0] = (idle._stages[0][0], collect, "collections")
    idle.drained()
    time.sleep(0.25)
    assert log == ["collect"]


def test_stages_run_on_the_submitted_executor_not_the_timer_thread():
    ran_on = []
    done = threading.Event()
    box = {}

    def submit(fn):
        box["fn"] = fn

    idle = IdleMemory(
        submit,
        lambda: False,
        collect_after_s=0.01,
        trim_after_s=0.02,
        collect=lambda: ran_on.append(threading.current_thread().name),
        trim=lambda: done.set(),
    )
    idle.drained()
    assert _wait(lambda: "fn" in box)
    assert ran_on == []  # the timer only submitted
    box.pop("fn")()
    assert ran_on == [threading.current_thread().name]


def _runner(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from tests.support.vlm_runner_batching_support import FakeDriver
    from yunshu_engine import batch_runner as vbr

    rn = vbr.BatchRunner(SimpleNamespace(language_model=object()), processor=None)
    rn.driver = FakeDriver()
    rn._executor = ThreadPoolExecutor(max_workers=1)
    return rn


def test_runner_drain_runs_collect_then_trim(monkeypatch):
    rn = _runner(monkeypatch)
    seen = []
    rn.ledger._idle = IdleMemory(
        rn._executor.submit,
        rn.ledger.busy,
        collect_after_s=0.02,
        trim_after_s=0.05,
        collect=lambda: seen.append("collect"),
        trim=lambda: seen.append("trim"),
    )
    assert list(rn.iter_tokens([1, 2, 3], max_tokens=2, prompt_kwargs={}))
    assert _wait(lambda: seen == ["collect", "trim"])
    rn._executor.shutdown(wait=True)


def test_runner_request_cancels_pending_idle_schedule(monkeypatch):
    rn = _runner(monkeypatch)
    seen = []
    idle = IdleMemory(
        rn._executor.submit,
        rn.ledger.busy,
        collect_after_s=0.4,
        trim_after_s=0.8,
        collect=lambda: seen.append("collect"),
        trim=lambda: seen.append("trim"),
    )
    rn.ledger._idle = idle
    idle.drained()
    assert idle._timer is not None
    # a request submitted to the runner cancels the schedule armed by the earlier drain;
    # its own drain then re-arms it, so only one pass runs after the last request
    assert list(rn.iter_tokens([1, 2, 3], max_tokens=1, prompt_kwargs={}))
    assert _wait(lambda: seen == ["collect", "trim"], timeout=5)
    assert seen == ["collect", "trim"]
    rn._executor.shutdown(wait=True)


def test_idle_trim_releases_host_allocator_after_mlx(monkeypatch):
    from yunshu_engine import footprint_sampler, idle_memory, mlx_executor

    calls = []
    monkeypatch.setattr(idle_memory.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(idle_memory, "_gib", lambda: (20, 0))
    monkeypatch.setattr(
        mlx_executor, "sync_and_clear_cache", lambda: calls.append("mlx")
    )
    monkeypatch.setattr(
        footprint_sampler, "return_freed_heap", lambda: calls.append("host") or 123
    )
    idle_memory._trim()
    assert calls == ["gc", "mlx", "host"]


def _beating(busy_flag, beats, heartbeat_s=0.02, trim_s=0.1):
    return IdleMemory(
        lambda fn: fn(),
        lambda: busy_flag["busy"],
        collect_after_s=0.01,
        trim_after_s=trim_s,
        collect=lambda: None,
        trim=lambda: None,
        heartbeat_s=heartbeat_s,
        beat=lambda: beats.append(time.monotonic()),
        release=lambda: beats.append("release"),
    )


@wall_clock
def test_heartbeat_keeps_the_gpu_warm_until_the_trim():
    beats, busy = [], {"busy": False}
    idle = _beating(busy, beats)
    idle.drained()
    assert _wait(lambda: idle.trims == 1)
    time.sleep(0.15)
    assert beats[-1] == "release"  # the trim gives the wired limit back
    # only beats before the trim (timer drift under load may drop the last one), then it stops
    assert 1 <= len(beats) - 1 == idle.beats <= 4


def test_beat_queued_before_the_trim_does_not_rewire_after_the_release():
    """2026-11-11 hosted CI: a beat that fired just before the trim ran after the release."""
    beats, busy = [], {"busy": False}
    idle = _beating(busy, beats, heartbeat_s=10.0)
    idle.drained()
    assert _wait(lambda: idle.trims == 1)
    idle._run_beat(3)  # the late beat lands on the executor after the trim
    assert "release" not in beats or beats[-1] == "release"
    assert all(b == "release" for b in beats)


def test_request_stops_the_heartbeat():
    beats, busy = [], {"busy": False}
    idle = _beating(busy, beats, heartbeat_s=0.03, trim_s=1.0)
    idle.drained()
    assert _wait(lambda: len(beats) >= 2)
    idle.activity()
    n = len(beats)
    time.sleep(0.15)
    assert len(beats) == n


def test_heartbeat_skips_while_busy_and_restarts_on_the_next_drain():
    beats, busy = [], {"busy": True}
    idle = _beating(busy, beats)
    idle.drained()
    time.sleep(0.1)
    assert beats == []
    busy["busy"] = False
    idle.drained()
    assert _wait(lambda: len(beats) >= 2)


def test_heartbeat_disabled_with_zero_period():
    beats, busy = [], {"busy": False}
    idle = _beating(busy, beats, heartbeat_s=0.0)
    idle.drained()
    assert _wait(lambda: idle.trims == 1)
    time.sleep(0.05)
    assert beats == []  # nothing held, so nothing released


def test_trim_releases_a_wired_limit_that_generation_raised_without_a_beat():
    """E8: heartbeat off (or no beat ran) and generation held the limit: the idle trim still gives it back."""
    beats, busy = [], {"busy": False}
    idle = IdleMemory(
        lambda fn: fn(),
        lambda: busy["busy"],
        collect_after_s=0.01,
        trim_after_s=0.05,
        collect=lambda: None,
        trim=lambda: None,
        heartbeat_s=0.0,
        release=lambda: beats.append("release"),
        held=lambda: True,
    )
    idle.drained()
    assert _wait(lambda: idle.trims == 1)
    assert _wait(lambda: beats == ["release"])


def test_close_cancels_the_pending_timers_and_later_drains_arm_nothing():
    """The timers hold the runner (bound methods) and so the model: a closed schedule must hold nothing."""
    from yunshu_engine.idle_memory import IdleMemory

    idle = IdleMemory(
        lambda fn: fn(),
        lambda: False,
        collect_after_s=60,
        trim_after_s=120,
        heartbeat_s=30,
    )
    idle.drained()
    assert idle._timer is not None and idle._beat_timer is not None
    idle.close()
    assert idle._timer is None and idle._beat_timer is None
    idle.drained()
    assert idle._timer is None and idle._beat_timer is None


@wall_clock
def test_a_late_collect_does_not_push_the_trim_back():
    """The trim is due ``trim_after_s`` after the drain, not after the collect that ran late (the MLX thread was
    busy storing a checkpoint): the trim fires right after a collect that overran it."""
    log, busy = [], {"busy": False}
    times: dict[str, float] = {}
    idle = _make(busy, log, collect_s=0.02, trim_s=0.3)

    def collect():
        time.sleep(0.25)  # the work that held the thread
        times["collect_end"] = time.monotonic()
        log.append("collect")

    def trim():
        times["trim"] = time.monotonic()
        log.append("trim")

    idle._stages[0] = (idle._stages[0][0], collect, "collections")
    idle._stages[1] = (idle._stages[1][0], trim, "trims")
    t0 = time.monotonic()
    idle.drained()
    assert _wait(lambda: log == ["collect", "trim"])
    # counted from the drain; from the collect it would be >= 0.57
    assert times["trim"] - t0 < 0.3 + 0.15


def test_releasers_run_before_the_trim_and_are_counted_per_name():
    log, busy = [], {"busy": False}
    idle = _make(busy, log)
    idle.register_releaser("image:z", lambda: log.append("release-image") or 100)
    idle.register_releaser("tts:k", lambda: log.append("release-tts"))
    idle.drained()
    assert _wait(lambda: log[-1:] == ["trim"])
    assert log == ["collect", "release-image", "release-tts", "trim"]
    c = idle.counters()
    assert c["trims"] == 1
    assert c["releasers"]["image:z"] == {"count": 1, "bytes": 100, "failures": 0}
    assert c["releasers"]["tts:k"] == {"count": 1, "bytes": 0, "failures": 0}


def test_a_failing_releaser_is_counted_and_does_not_stop_the_trim():
    log, busy = [], {"busy": False}
    idle = _make(busy, log)

    def boom():
        raise RuntimeError("x")

    idle.register_releaser("a", boom)
    idle.register_releaser("b", lambda: 7)
    idle.drained()
    assert _wait(lambda: log == ["collect", "trim"])
    c = idle.counters()["releasers"]
    assert c["a"]["failures"] == 1 and c["a"]["count"] == 0
    assert c["b"]["bytes"] == 7


def test_an_unregistered_releaser_no_longer_runs_but_keeps_its_counters():
    log, busy = [], {"busy": False}
    idle = _make(busy, log)
    idle.register_releaser("a", lambda: 1)
    idle.unregister_releaser("a")
    idle.drained()
    assert _wait(lambda: log == ["collect", "trim"])
    assert idle.counters()["releasers"]["a"]["count"] == 0


def test_the_global_trim_holds_no_llm_only_state():
    import inspect

    from yunshu_engine import idle_memory

    src = inspect.getsource(idle_memory._trim)
    # those are the LLM runner's releaser
    assert "replay" not in src and "ane_ffn" not in src


def test_runner_registers_its_idle_holders_and_unregisters_on_close(monkeypatch):
    rn = _runner(monkeypatch)
    idle = rn.ledger.idle()
    assert rn._idle_owner in idle.counters()["releasers"]
    assert idle._releasers[rn._idle_owner].__name__ == "release_idle_holders"
    rn.close()
    assert rn._idle_owner not in idle._releasers
    rn._executor.shutdown(wait=True)


def test_runner_holders_are_released_by_the_runners_service(monkeypatch):
    from yunshu_engine import ane_ffn_runtime, batch_runner
    from yunshu_engine.kernels import buffer_cache
    from yunshu_engine.round_driver import replay

    calls = []
    monkeypatch.setattr(
        buffer_cache, "clear_restore_buffers", lambda: calls.append("spares")
    )
    monkeypatch.setattr(ane_ffn_runtime, "release_idle", lambda: calls.append("ane"))
    monkeypatch.setattr(replay, "resident_bytes", lambda: 42)
    monkeypatch.setattr(replay, "clear", lambda: calls.append("replay"))
    assert batch_runner.release_idle_holders() == 42
    assert calls == ["ane", "replay", "spares"]


def test_recommended_wired_limit_asks_the_gpu_even_when_the_default_device_is_the_cpu(
    monkeypatch,
):
    """A CPU default device reports no working set (the zero-adapt census runs on it): the GPU's figure is the one asked for."""
    import mlx.core as mx

    from yunshu_engine import idle_memory

    def info(device=None):
        if device is mx.gpu:
            return {"max_recommended_working_set_size": 123}
        return {"architecture": "x"}  # the CPU default: no working-set keys

    monkeypatch.setattr(mx, "device_info", info, raising=False)
    assert idle_memory.recommended_wired_limit() == 123


def test_the_mac_is_kept_awake_from_the_first_request_until_drained(monkeypatch):
    from yunshu_engine.power import SleepGuard

    log = []
    guard = SleepGuard(
        take=lambda: log.append("take") or 7,
        give=lambda i: log.append(f"give {i}"),
    )
    idle = _make({"busy": False}, [])
    idle._awake = guard
    idle.activity()
    idle.activity()
    idle.drained()
    idle.drained()
    assert log == ["take", "give 7"]
    idle.activity()
    idle.close()
    assert log[-2:] == ["take", "give 7"]

    monkeypatch.setenv("YUNSHU_PREVENT_SLEEP", "0")
    log.clear()
    guard.hold()
    assert log == []


def test_a_refused_request_and_a_crashed_slice_leave_no_assertion_behind(monkeypatch):
    from types import SimpleNamespace

    from yunshu_engine.batch_runner import BatchRunner
    from yunshu_engine.power import SleepGuard

    log = []
    runner = BatchRunner(SimpleNamespace(language_model=None), None)
    guard = SleepGuard(
        take=lambda: log.append("take") or 7, give=lambda i: log.append("give")
    )
    monkeypatch.setattr(runner.ledger.idle(), "_awake", guard)
    runner._emit = lambda job, item: None
    runner._stopping = True
    runner._submit(SimpleNamespace(cancel_event=None))
    assert log == []
    runner._stopping = False

    def boom(resubmit):
        raise ValueError("slice")

    runner._drive_slice_body = boom
    runner._hold_wired_limit = lambda: None
    runner._drive_slice()
    assert log == ["take", "give"]


def _guarded(log, busy, held):
    def raise_limit():
        held[0] = True
        log.append("raise")

    def release():
        held[0] = False
        log.append("release")

    return IdleMemory(
        lambda fn: fn(),
        lambda: busy["busy"],
        collect_after_s=0.01,
        trim_after_s=0.05,
        collect=lambda: None,
        trim=lambda: log.append("trim"),
        heartbeat_s=0.01,
        beat=lambda: log.append("beat"),
        release=release,
        held=lambda: held[0],
        raise_limit=raise_limit,
    )


def test_weights_stay_wired_while_a_job_runs_beside_an_idle_model():
    log, busy, held = [], {"busy": False}, [False]
    idle = _guarded(log, busy, held)
    idle.protect(True)  # the model has been idle for long: its limit was given back
    idle.protect(True)
    assert _wait(lambda: log.count("beat") > 10)  # longer than one idle window
    assert log[0] == "raise" and log.count("raise") == 1 and "release" not in log
    # a request comes and ends: the idle trim gives the pool back, not the limit
    busy["busy"] = True
    idle.activity()
    busy["busy"] = False
    idle.drained()
    assert _wait(lambda: "trim" in log)
    beats = log.count("beat")
    assert _wait(lambda: log.count("beat") > beats + 10)
    assert "release" not in log and held[0]
    idle.protect(False)  # the job has ended
    assert log[-1] == "release" and not held[0]
    beats = log.count("beat")
    time.sleep(0.05)
    assert log.count("beat") <= beats + 1
    idle.close()


def test_a_job_that_ends_inside_the_idle_window_leaves_the_release_to_the_trim():
    log, busy, held = [], {"busy": False}, [True]
    idle = _guarded(log, busy, held)
    idle.protect(True)
    idle.drained()
    idle.protect(False)
    assert "release" not in log
    assert _wait(lambda: "release" in log)
    assert log.index("trim") < log.index("release")
    idle.close()


def test_a_busy_runner_is_not_touched_by_the_guard():
    log, busy, held = [], {"busy": True}, [False]
    idle = _guarded(log, busy, held)
    idle.protect(True)
    idle.protect(False)
    assert log == []
    idle.close()


def test_one_failed_beat_does_not_end_the_guard():
    log, busy, held = [], {"busy": False}, [False]
    idle = _guarded(log, busy, held)

    def beat():
        log.append("beat")
        if log.count("beat") == 2:
            raise RuntimeError("the GPU was reset")

    idle._beat = beat
    idle.protect(True)
    assert _wait(lambda: log.count("beat") > 5)
    idle.protect(False)
    idle.close()


def test_weights_that_only_the_room_keeps_wired_go_at_once():
    log, busy, held = [], {"busy": False}, [False]
    idle = _guarded(log, busy, held)
    assert not idle.let_go()  # nothing is held
    idle.protect(True)
    idle.drained()
    assert not idle.let_go()  # the idle window of a request, which has always held them
    assert _wait(lambda: "trim" in log)
    assert _wait(lambda: idle._timer is None)
    assert held[0] and "release" not in log
    assert idle.let_go() and log[-1] == "release" and not held[0]
    assert not idle.let_go()
    # a request that waits for room holds the limit itself: its own idle window gives it back
    idle.protect(True)
    busy["busy"] = True
    idle.activity()
    assert idle.let_go() and held[0]
    busy["busy"] = False
    idle.drained()
    assert _wait(lambda: not held[0])
    idle.close()


def test_weights_lifecycle_gates_heartbeat_and_wired_limit():
    from yunshu_engine.memory_ledger import Kind, MemoryLedger

    events = []
    ledger = MemoryLedger(submit=lambda fn: fn())
    idle = IdleMemory(
        lambda fn: fn(),
        ledger.busy,
        heartbeat_s=0.02,
        collect_after_s=2,
        trim_after_s=3,
        beat=lambda: events.append("beat"),
        raise_limit=lambda: events.append("raise"),
        held=lambda: "raise" in events and "release" not in events,
        release=lambda: events.append("release"),
        has_weights=ledger.has_weights,
    )
    ledger._idle = idle
    try:
        idle.drained()
        idle.protect(True)
        time.sleep(0.07)
        assert events == []
        first = ledger.reserve("first", Kind.WEIGHTS, 10)
        time.sleep(0.07)
        assert "raise" in events and "beat" in events
        second = ledger.reserve("second", Kind.WEIGHTS, 10)
        first.release()
        before = events.count("beat")
        time.sleep(0.07)
        assert events.count("beat") > before
        second.release()
        before = events.count("beat")
        time.sleep(0.07)
        assert events.count("beat") == before
    finally:
        ledger.close()


def test_protect_without_weights_does_not_arm_zero_period_heartbeat(monkeypatch):
    events = []
    idle = IdleMemory(
        lambda fn: fn(),
        lambda: False,
        heartbeat_s=0,
        beat=lambda: events.append("beat"),
        raise_limit=lambda: events.append("raise"),
        has_weights=lambda: False,
    )
    monkeypatch.setattr(idle, "_arm_beat", lambda _left: pytest.fail("heartbeat armed"))
    try:
        idle.protect(True)
        assert idle._protected
        assert events == []
    finally:
        idle.close()
