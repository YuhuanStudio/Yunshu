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
