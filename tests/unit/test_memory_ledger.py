"""The process MemoryLedger: leases, fit planning, the one eviction policy, non-LLM admission and the union busy flag."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from yunshu_engine.memory_admission import GIB, HostMemory, MemoryAdmissionError
from yunshu_engine.memory_ledger import (
    Kind,
    MemoryLedger,
    plan_fit,
)


def _host(available_gib: float, level: int = 1) -> HostMemory:
    return HostMemory(
        total=128 * GIB, available=int(available_gib * GIB), swap_used=0, level=level
    )


def _ledger(
    *, avail_gib: float = 100.0, free_gib: float | None = 100.0, active: int = 0
) -> MemoryLedger:
    """A ledger whose host reading, ceiling and active memory are simulated (no MLX)."""
    ledger = MemoryLedger(
        read=lambda: _host(avail_gib),
        active_bytes=lambda: active,
        working_set=lambda: 100 * GIB,
        submit=lambda fn: None,  # idle collect / trim / beat never run MLX work here
    )
    ledger.ceiling_free = lambda: None if free_gib is None else int(free_gib * GIB)  # type: ignore[method-assign]
    ledger.reclaimable_bytes = lambda: 0  # type: ignore[method-assign]
    return ledger


def test_leases_total_and_snapshot():
    ledger = _ledger()
    a = ledger.reserve("model:a", Kind.WEIGHTS, 10 * GIB)
    ledger.reserve("model:b", Kind.WEIGHTS, 5 * GIB)
    w = ledger.reserve("img:1", Kind.WORKSPACE, GIB)
    assert ledger.total(Kind.WEIGHTS) == 15 * GIB
    assert ledger.total(Kind.WORKSPACE) == GIB
    assert ledger.total(owner="model:a") == 10 * GIB
    ledger.register_source("apc_ram:a", "cache", lambda: 3 * GIB, evictable=True)
    rows = {r["owner"]: r for r in ledger.snapshot()}
    assert rows["model:a"]["bytes"] == 10 * GIB and not rows["model:a"]["evictable"]
    assert rows["apc_ram:a"]["bytes"] == 3 * GIB and rows["apc_ram:a"]["evictable"]
    a.release()
    a.release()  # twice is harmless
    w.release()
    assert ledger.total() == 5 * GIB
    with pytest.raises(ValueError):
        ledger.reserve("x", "bogus", 1)


def test_plan_fit_verdicts_and_victim_order():
    victims = [("old", 30), ("mid", 30), ("new", 30)]
    fits = plan_fit(10, 100, 10, victims)
    assert fits.verdict == "fits" and fits.would_evict == ()
    tight = plan_fit(10, 100, 88, victims)  # fits, under 5% spare
    assert tight.verdict == "tight" and tight.would_evict == ()
    evict = plan_fit(50, 100, 90, victims)
    assert evict.verdict == "tight" and evict.would_evict == ("old", "mid")
    assert evict.free_bytes == 10 and evict.free_after_bytes == 70
    nope = plan_fit(500, 100, 90, victims)
    assert nope.verdict == "wont_fit" and nope.would_evict == ()


class _Evictor:
    def __init__(self, ledger_state: dict, ids: list[str], loaded: int | None = None):
        self.state = ledger_state
        self.ids = ids
        self.loaded = len(ids) if loaded is None else loaded
        self.evicted: list[str] = []
        self.exclude_seen: list[str | None] = []

    def loaded_evictable(self) -> int:
        return self.loaded

    async def evict_lru(self, exclude=None):
        self.exclude_seen.append(exclude)
        if not self.ids:
            return None
        victim = self.ids.pop(0)
        self.evicted.append(victim)
        self.state["active"] -= 20 * GIB
        return victim


@pytest.mark.asyncio
async def test_enforce_evicts_lru_until_under_the_budget():
    state = {"active": 70 * GIB}
    ledger = MemoryLedger(
        active_bytes=lambda: state["active"], working_set=lambda: None
    )
    ledger.budget_bytes = 40 * GIB
    ev = _Evictor(state, ["a", "b", "c"])
    assert await ledger.enforce(ev) == ["a", "b"]  # 70 -> 50 -> 30 GiB
    assert ledger.enforcements == 2


@pytest.mark.asyncio
async def test_enforce_never_evicts_the_only_model_on_a_poll():
    state = {"active": 70 * GIB}
    ledger = MemoryLedger(
        active_bytes=lambda: state["active"], working_set=lambda: None
    )
    ledger.budget_bytes = 40 * GIB
    ev = _Evictor(state, ["only"], loaded=1)
    assert await ledger.enforce(ev) == []
    assert ev.evicted == []


@pytest.mark.asyncio
async def test_enforce_after_a_load_spares_the_new_model_and_uses_the_pressure_threshold():
    state = {"active": 95 * GIB}
    ledger = MemoryLedger(
        active_bytes=lambda: state["active"], working_set=lambda: 100 * GIB
    )
    ev = _Evictor(state, ["old"], loaded=2)
    assert await ledger.enforce(ev, threshold=0.9, exclude="new") == ["old"]
    assert ev.exclude_seen == ["new"]
    # 75 GiB of 100: under the threshold now, nothing more to do
    assert ledger.over_limit(0.9) is None


@pytest.mark.asyncio
async def test_enforce_stops_when_nothing_can_be_unloaded():
    state = {"active": 95 * GIB}
    ledger = MemoryLedger(
        active_bytes=lambda: state["active"], working_set=lambda: 100 * GIB
    )
    ev = _Evictor(state, [], loaded=3)
    assert await ledger.enforce(ev, threshold=0.9, exclude="new") == []


def test_pressure_reads_active_over_the_working_set():
    ledger = MemoryLedger(active_bytes=lambda: 50 * GIB, working_set=lambda: 100 * GIB)
    assert ledger.pressure() == 0.5
    assert MemoryLedger(working_set=lambda: None).pressure() is None


@pytest.mark.asyncio
async def test_request_on_an_idle_server_is_admitted_and_holds_a_workspace_lease():
    ledger = _ledger()
    async with ledger.request("img", 5 * GIB) as lease:
        assert lease.kind == Kind.WORKSPACE and ledger.total(Kind.WORKSPACE) == 5 * GIB
        assert ledger.busy()
    assert ledger.total(Kind.WORKSPACE) == 0


@pytest.mark.asyncio
async def test_request_too_big_for_an_idle_server_is_refused_not_waited():
    ledger = _ledger(free_gib=4.0)
    with pytest.raises(MemoryAdmissionError):
        async with ledger.request("img", 20 * GIB):
            raise AssertionError("must not run")
    assert ledger.refusals == 1 and ledger.total(Kind.WORKSPACE) == 0


@pytest.mark.asyncio
async def test_a_second_request_waits_for_headroom_then_runs():
    ledger = _ledger(avail_gib=20.0, free_gib=20.0)
    order: list[str] = []
    first_in = asyncio.Event()
    release_first = asyncio.Event()

    async def first():
        async with ledger.request("a", 14 * GIB):
            order.append("a-in")
            first_in.set()
            await release_first.wait()
        order.append("a-out")

    async def second():
        await first_in.wait()
        async with ledger.request("b", 14 * GIB):  # 14 + 14 > 20 - reserve: held
            order.append("b-in")

    t1, t2 = asyncio.create_task(first()), asyncio.create_task(second())
    await asyncio.sleep(0.3)
    assert order == ["a-in"] and ledger.holds == 1
    release_first.set()
    await asyncio.wait_for(asyncio.gather(t1, t2), 5)
    assert order == ["a-in", "a-out", "b-in"]


@pytest.mark.asyncio
async def test_a_short_room_asks_the_caches_to_give_bytes_back_before_the_work_runs(
    monkeypatch,
):
    ledger = _ledger(avail_gib=60.0, free_gib=8.0)
    given: list[int] = []

    def reclaim(want: int) -> int:
        given.append(want)
        return want

    ledger.register_source(
        "held_reply:m",
        "cache",
        lambda: 6 * GIB,
        evictable=True,
        reclaim=reclaim,
        order=2,
    )
    monkeypatch.setattr(
        "yunshu_engine.mlx_executor.get_mlx_executor",
        lambda: SimpleNamespace(submit=None),
    )

    async def inline(self, want):  # the MLX thread is not available in a unit test
        return self.reclaim(want)

    monkeypatch.setattr(MemoryLedger, "areclaim", inline)
    async with ledger.request(
        "img", 9 * GIB
    ):  # needs ~10 GiB with the margin, 8 free before the cache
        pass
    assert given and given[0] > 0


def test_memory_admission_setting_off_admits_everything(monkeypatch):
    monkeypatch.setenv("YUNSHU_MEMORY_ADMISSION", "0")
    ledger = _ledger(free_gib=1.0)
    assert ledger.admit("img", 50 * GIB).admit


def test_busy_is_the_union_over_every_host():
    ledger = _ledger()
    flag = {"busy": False}
    token = ledger.add_busy_source(lambda: flag["busy"])
    assert not ledger.busy()
    flag["busy"] = True
    assert ledger.busy()
    flag["busy"] = False
    with ledger.activity():
        assert ledger.busy()
    assert not ledger.busy()
    ledger.remove_busy_source(token)
    ledger.close()


def test_activity_scope_on_a_server_without_a_runner_arms_the_idle_return():
    ledger = _ledger()
    from yunshu_engine.idle_memory import IdleMemory

    seen: list[str] = []
    ledger._idle = IdleMemory(
        lambda fn: fn(),
        ledger.busy,
        collect_after_s=0.02,
        trim_after_s=0.05,
        collect=lambda: seen.append("collect"),
        trim=lambda: seen.append("trim"),
        heartbeat_s=0,
    )
    with ledger.activity():
        pass  # an image / speech request ended: nothing else is running
    deadline = time.monotonic() + 3
    while seen != ["collect", "trim"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == ["collect", "trim"]
    ledger.close()


def test_another_hosts_busy_flag_defers_the_idle_return():
    ledger = _ledger()
    from yunshu_engine.idle_memory import IdleMemory

    seen: list[str] = []
    ledger._idle = IdleMemory(
        lambda fn: fn(),
        ledger.busy,
        collect_after_s=0.02,
        trim_after_s=0.05,
        collect=lambda: seen.append("collect"),
        trim=lambda: seen.append("trim"),
        heartbeat_s=0,
    )
    ledger.add_busy_source(lambda: True)  # an LLM runner is decoding
    with ledger.activity():
        pass
    time.sleep(0.3)
    assert seen == []  # the pool is not trimmed under the runner's request
    ledger.close()


def test_a_host_with_its_own_estimator_reports_committed_bytes_to_every_other_host():
    ledger = _ledger(avail_gib=20.0, free_gib=20.0)
    # the default reserve depends on the machine
    ledger.admission().reserve = int(6.4 * GIB)
    live = {"n": 14 * GIB}
    ledger.register_committed_source("llm:m", lambda: live["n"])
    assert ledger.committed_bytes() == 14 * GIB
    # the LLM rows still have 14 GiB to grow into: a 6 GiB image request is held while one runs ...
    assert not ledger.judge(6 * GIB, ledger.committed_bytes(), True).admit
    live["n"] = 0  # ... and admitted once they have materialized or finished
    assert ledger.judge(6 * GIB, ledger.committed_bytes(), True).admit
    ledger.unregister_committed_source("llm:m")
    assert ledger.committed_bytes() == 0


def test_a_failing_committed_source_counts_as_zero():
    ledger = _ledger()

    def boom() -> int:
        raise RuntimeError

    ledger.register_committed_source("llm:m", boom)
    assert ledger.committed_bytes() == 0


def test_judge_counts_a_refusal_for_the_llm_gate_and_for_the_ledger_alike():
    ledger = _ledger(free_gib=4.0)
    assert ledger.judge(20 * GIB, 0, False).refuse
    assert ledger.refusals == 1
    # any HostAdmission-shaped host goes through the same call
    gate = ledger.admission()
    assert ledger.judge(20 * GIB, 0, False, host=gate).refuse
    assert ledger.refusals == 2
    late = ledger.judge(
        1 * GIB, 0, False, waited_s=5.0
    )  # fits without the reserve: served after the idle wait
    assert late.admit and ledger.refusals == 2


def test_pressure_refusal_only_with_running_requests_and_over_threshold(monkeypatch):
    from yunshu_engine import settings

    ledger = _ledger(active=96 * GIB)  # 96% of the 100 GiB working set
    monkeypatch.setattr(
        settings,
        "get",
        lambda k, *a, **kw: 0.95 if k == "YUNSHU_MEMORY_PRESSURE_REJECT" else None,
    )
    assert ledger.pressure_refusal(0) is None  # an idle server never refuses
    assert ledger.pressure_refusal(2) == pytest.approx(0.96)
    assert _ledger(active=50 * GIB).pressure_refusal(2) is None


def test_only_the_ledger_calls_the_host_admission_decision():
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2] / "python"
    hits = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p.name != "memory_ledger.py"
        and "yunshu_verify" not in p.parts
        and re.search(r"\b(gate|admission\(\)|host)\.decide\(", p.read_text())
    ]
    assert hits == []


def test_judge_counts_every_verdict_by_kind():
    ledger = _ledger(avail_gib=20.0, free_gib=20.0)
    ledger.admission().reserve = int(6.4 * GIB)
    ledger.judge(1 * GIB, 0, False)  # admit
    ledger.judge(14 * GIB, 0, True)  # held: live headroom under the reserve
    ledger.judge(40 * GIB, 0, False)  # refused: cannot fit alone
    assert ledger.verdicts == {"admit": 1, "hold": 1, "refuse": 1}


def test_driver_jobs_snapshot_survives_a_mutating_mlx_thread():
    import threading
    from types import SimpleNamespace

    from yunshu_engine.batch_runner import BatchRunner

    r = BatchRunner.__new__(BatchRunner)
    r.memory_gate = SimpleNamespace(kv_per_token=1)
    r._lock = threading.Lock()
    r.ledger = MemoryLedger()
    stop = threading.Event()
    r._driver_jobs = {}

    def churn():  # the MLX thread: rows join and leave without the runner lock
        i = 0
        while not stop.is_set():
            r._driver_jobs[i] = SimpleNamespace(
                terminal=False,
                mem_est=0,
                stats=SimpleNamespace(cached_tokens=0, prefill_done=0, generated=0),
            )
            r._driver_jobs.pop(i - 50, None)
            i += 1

    t = threading.Thread(target=churn)
    t.start()
    try:
        for _ in range(3000):
            r.committed_now()  # a "dictionary changed size" here would raise
    finally:
        stop.set()
        t.join()


def test_close_of_a_replaced_runner_keeps_the_new_runners_committed_source():
    ledger = _ledger()
    old, new = (lambda: 1), (lambda: 2)
    ledger.register_committed_source("llm:m", old)
    ledger.register_committed_source("llm:m", new)  # the reloaded engine's runner
    ledger.unregister_committed_source("llm:m", old)  # the old runner closes late
    assert ledger.committed_bytes() == 2
    ledger.unregister_committed_source("llm:m", new)
    assert ledger.committed_bytes() == 0


@pytest.mark.asyncio
async def test_a_non_llm_hold_ends_in_a_retryable_refusal_and_is_counted_once():
    from yunshu_engine.memory_admission import MemoryBusyError

    ledger = _ledger(avail_gib=20.0, free_gib=20.0)
    ledger.admission().reserve = int(6.4 * GIB)
    ledger.HOLD_MAX_S = 0.2
    # running rows still growing into the room
    ledger.register_committed_source("llm:m", lambda: 14 * GIB)
    # something is running, so a hold, never an idle refusal
    ledger.add_busy_source(lambda: True)
    with pytest.raises(MemoryBusyError) as e:
        async with ledger.request("img", 6 * GIB):
            raise AssertionError("must not run")
    assert e.value.retry_after_s == ledger.RETRY_AFTER_S
    assert ledger.busy_refusals == 1 and ledger.refusals == 0
    assert ledger.last_busy_reason == str(e.value) and ledger.last_busy_t is not None
    assert ledger.unmaterialized_bytes() == 14 * GIB
    assert ledger.verdicts["hold"] == 1  # a request, not the ~4 polls it made
    assert ledger.total(Kind.WORKSPACE) == 0


def test_a_busy_refusal_is_a_503_with_retry_after():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from yunshu_engine.memory_admission import MemoryBusyError
    from yunshu_gateway.error_handlers import install_error_handlers
    from yunshu_gateway.wire.errors import classify

    app = FastAPI()
    install_error_handlers(app)

    @app.get("/boom")
    async def boom():
        raise MemoryBusyError("held", 5)

    r = TestClient(app).get("/boom")
    assert r.status_code == 503 and r.headers["retry-after"] == "5"
    assert r.json()["error"]["code"] == "memory_busy"
    info = classify(MemoryBusyError("held", 5))
    assert (info.status, info.retryable, info.kind) == (503, True, "memory_busy")


def _over_ledger(monkeypatch, active_gib, budget_gib=60):
    active = [active_gib * GIB]
    ledger = MemoryLedger()
    ledger.budget_bytes = budget_gib * GIB
    monkeypatch.setattr(ledger, "active_bytes", lambda: active[0])
    return ledger, active


@pytest.mark.asyncio
@pytest.mark.parametrize("loaded", [["a"], ["a", "b"]])
async def test_caches_are_given_back_before_a_model_is_unloaded(loaded, monkeypatch):
    """B-046: a heavy app opens beside an idle server: the caches go first, and even a lone model gives them back."""
    ledger, active = _over_ledger(monkeypatch, 70)
    asked = []

    def reclaim(want):
        asked.append(want)
        active[0] -= want
        return want

    ledger.register_source("apc", "cache", lambda: 0, evictable=True, reclaim=reclaim)
    evictor = _Evictor({"active": active[0]}, list(loaded))
    assert await ledger.enforce(evictor) == []
    assert asked == [10 * GIB]


@pytest.mark.asyncio
async def test_bytes_the_writer_still_holds_keep_the_model(monkeypatch):
    ledger, active = _over_ledger(monkeypatch, 66)
    held = [6 * GIB]
    ledger.register_source(
        "apc",
        "cache",
        lambda: 0,
        evictable=True,
        reclaim=lambda w: 0,
        coming=lambda: held[0],
    )
    evictor = _Evictor({"active": active[0]}, ["a", "b"])
    assert await ledger.enforce(evictor) == []  # the poll waits for the next pass
    assert evictor.evicted == []

    # after a load the writer is waited for; what it frees keeps the model
    async def land():
        held[0], active[0] = 0, 60 * GIB

    landing = asyncio.get_running_loop().call_later(
        0.3, lambda: asyncio.ensure_future(land())
    )
    assert await ledger.enforce(evictor, exclude="new") == []
    landing.cancel()
    assert evictor.evicted == []


@pytest.mark.asyncio
async def test_a_model_is_unloaded_when_the_caches_are_not_enough(monkeypatch):
    ledger, active = _over_ledger(monkeypatch, 90)

    class Evict:
        def loaded_evictable(self):
            return 2

        async def evict_lru(self, exclude):
            active[0] -= 40 * GIB
            return "old"

    assert await ledger.enforce(Evict()) == ["old"]


def test_the_size_of_the_machine_is_asked_without_loading_the_model_library():
    """The gateway's tick asked for it through apc_manager: mlx-vlm was imported in the middle of a start."""
    import subprocess
    import sys

    code = (
        "import sys; from yunshu_engine import memory_ledger as m; assert m._physical_bytes() > 1 << 30; "
        "print('mlx_vlm' in sys.modules, 'yunshu_engine.apc_manager' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.split() == ["False", "False"], out.stderr[-400:]
