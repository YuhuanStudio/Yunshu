"""A person's request is refused for memory only if it would not fit without the other models either (gpuq 1224-054350: 507
although an idle model held 2 GiB)."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from types import SimpleNamespace

import pytest

from yunshu_engine import memory_admission as ma
from yunshu_engine import memory_ledger, model_manager
from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.memory_admission import (
    HostMemory,
    MemoryAdmissionError,
    MemoryBusyError,
)
from yunshu_engine.memory_ledger import Kind, MemoryLedger
from yunshu_engine.model_manager import ModelManager, ModelType, lease_scope
from yunshu_engine.request_tracker import current_priority
from yunshu_engine.serving.work_scheduler import Presence

GB = 1 << 30
CEILING = 16 * GB


class Engine:
    def __init__(self, active=False):
        self.active = active

    def has_active_requests(self):
        return self.active


@pytest.fixture
def mac(monkeypatch):
    """16 GiB for models and requests (``--max-memory``); the Mac itself has plenty unless ``host`` says less."""
    state = SimpleNamespace(used=0, host=100 * GB, slow=0.0, gone=[])
    ledger = MemoryLedger(
        read=lambda: HostMemory(128 * GB, state.host, 0, 1),
        working_set=lambda: None,
        active_bytes=lambda: state.used,
        submit=lambda fn: fn(),
    )
    monkeypatch.setattr(ledger, "ceiling_free", lambda: CEILING - state.used)
    monkeypatch.setattr(ledger, "reclaimable_bytes", lambda: 0)
    ledger.admission()._ceiling_free = ledger.ceiling_free
    ledger.admission().reserve = GB
    monkeypatch.setattr(MemoryLedger, "HOLD_MAX_S", 1.0)
    monkeypatch.setattr(memory_ledger, "IDLE_WAIT_S", 0.05)
    monkeypatch.setattr(ma, "IDLE_WAIT_S", 0.05)
    monkeypatch.setattr(model_manager, "SPARE_EVERY_S", 0.02)
    fresh = Presence()
    monkeypatch.setattr(model_manager, "PRESENCE", fresh)
    monkeypatch.setattr(memory_ledger, "PRESENCE", fresh)
    monkeypatch.setattr(model_manager, "get_ledger", lambda: ledger)
    manager = ModelManager(max_memory_bytes=None, kv_reserve_ratio=0.0)

    async def unload(model_id, force=False):
        e = manager._entries[model_id]
        if e.leases or e.engine.active:
            return False
        e.is_loaded, e.engine = False, None
        await asyncio.sleep(state.slow)
        state.used -= e.estimated_bytes
        state.host += e.estimated_bytes
        ma.HostAdmission.forget_all()
        e.lease.release()
        e.lease = None
        state.gone.append(model_id)
        return True

    monkeypatch.setattr(manager, "_unload_model_locked", unload)

    def add(name, size, *, active=False, pinned=False, loaded=True):
        manager.register_model(
            name, "/x/" + name, estimated_bytes=size, model_type=ModelType.LLM
        )
        e = manager._entries[name]
        e.is_pinned = pinned
        if loaded:
            e.is_loaded, e.engine = True, Engine(active)
            e.lease = ledger.reserve(f"model:{name}", Kind.WEIGHTS, size)
            state.used += size
        return e

    state.ledger, state.manager, state.add = ledger, manager, add
    return state


async def _with_manager(mac, work):
    """As in the server: the manager's loop runs, and the request holds its own model."""
    loop = asyncio.create_task(mac.manager.sweep_loop())
    await asyncio.sleep(0)
    try:
        with lease_scope():
            mac.manager.hold_loaded(mac.manager._entries["mine"])
            return await asyncio.wait_for(work(), 10)
    finally:
        loop.cancel()


def _media(mac, need):
    async def work():
        async with mac.ledger.request("image", need):
            return CEILING - mac.used

    return work


def _chat(mac, need, priority=0):
    """The round driver's admission, asked again until it says yes."""
    runner = BatchRunner(SimpleNamespace(language_model=object()), processor=None)
    runner.ledger = mac.ledger
    gate = ma.MemoryGate(
        kv_per_token=0,
        act_per_token=0,
        reserve_bytes=GB,
        ceiling_free=mac.ledger.ceiling_free,
        read=lambda: HostMemory(128 * GB, mac.host, 0, 1),
    )
    gate.estimate = lambda n, max_tokens: need
    runner.memory_gate = gate
    runner.weights_lease = lambda: mac.manager._entries["mine"].lease

    async def work():
        event = threading.Event()
        event.scheduling_priority = priority
        job = runner._new_job([1, 2, 3], max_tokens=2, cancel_event=event)
        # on the MLX thread there is no request context
        while await asyncio.to_thread(
            lambda: contextvars.Context().run(runner._memory_wait, job, [])
        ):
            await asyncio.sleep(0.01)
        return CEILING - mac.used

    return work


ways = pytest.mark.parametrize("way", [_media, _chat], ids=["media", "chat"])


@ways
def test_an_idle_model_goes_and_the_user_is_answered(mac, way):
    mac.add("mine", 6 * GB)
    mac.add("idle", 8 * GB)
    mac.slow = 0.2  # its memory comes back later than it is unloaded
    assert asyncio.run(_with_manager(mac, way(mac, 5 * GB))) == 10 * GB
    assert mac.gone == ["idle"]


@ways
def test_the_smallest_that_is_enough_goes(mac, way, monkeypatch):
    # under the ceiling all of a model counts already: nothing is added for what macOS may have compressed of it
    monkeypatch.setattr(ma.HostAdmission, "perhaps_ours", lambda self: 5 * GB)
    mac.add("mine", 4 * GB)
    mac.add("small", 3 * GB)
    mac.add("big", 7 * GB)
    asyncio.run(_with_manager(mac, way(mac, 4 * GB)))
    assert mac.gone == ["small"]


@ways
def test_a_model_in_use_is_waited_for(mac, way):
    mac.add("mine", 6 * GB)
    busy = mac.add("busy", 8 * GB, active=True)

    async def main():
        work = asyncio.create_task(_with_manager(mac, way(mac, 5 * GB)))
        await asyncio.sleep(0.2)
        assert not work.done() and mac.gone == []
        busy.engine.active = False
        return await work

    assert asyncio.run(main()) == 10 * GB
    assert mac.gone == ["busy"]


@ways
def test_the_wait_has_an_end_and_a_reason(mac, way):
    mac.add("mine", 6 * GB)
    mac.add("busy", 8 * GB, active=True)
    t = time.monotonic()
    with pytest.raises(MemoryBusyError, match="'busy'") as e:
        asyncio.run(_with_manager(mac, way(mac, 5 * GB)))
    assert 0.9 < time.monotonic() - t < 3 and e.value.retry_after_s > 0
    assert mac.gone == []


@ways
@pytest.mark.parametrize("pinned", [True, False])
def test_what_never_fits_is_refused_at_once_and_takes_nothing(mac, way, pinned):
    mac.add("mine", 6 * GB)
    mac.add("other", 8 * GB, pinned=pinned)
    t = time.monotonic()
    with pytest.raises(MemoryAdmissionError) as e:
        asyncio.run(_with_manager(mac, way(mac, (5 if pinned else 12) * GB)))
    assert not isinstance(e.value, MemoryBusyError)
    assert "only 2.00 GiB" in getattr(e.value, "detail", str(e.value))
    assert time.monotonic() - t < 0.5 and mac.gone == []


@pytest.mark.parametrize("way", ["media", "chat"])
def test_background_work_takes_no_model(mac, way):
    mac.add("mine", 6 * GB)
    mac.add("idle", 8 * GB)
    need = 5 * GB
    work = _chat(mac, need, priority=-1) if way == "chat" else _media(mac, need)

    async def main():
        token = current_priority.set(-1)
        try:
            return await _with_manager(mac, work)
        finally:
            current_priority.reset(token)

    t = time.monotonic()
    with pytest.raises(MemoryAdmissionError) as e:
        asyncio.run(main())
    assert not isinstance(e.value, MemoryBusyError)  # as before: at once
    assert time.monotonic() - t < 0.5 and mac.gone == []


@ways
def test_beside_running_work_an_idle_model_goes_after_a_moment(mac, way):
    """The other work may take minutes, and the idle model is all that is in the way."""
    mac.add("mine", 6 * GB)
    mac.add("idle", 6 * GB)
    running = mac.ledger.reserve("video", Kind.WORKSPACE, GB)
    asyncio.run(_with_manager(mac, way(mac, 4 * GB)))
    assert mac.gone == ["idle"]
    running.release()


@ways
def test_the_macs_own_memory_counts_like_the_ceiling(mac, way):
    """No ceiling in the way: this Mac is full, and unloading helps although it takes longer than the wait for others."""
    mac.add("mine", 2 * GB)
    mac.add("idle", 6 * GB)
    mac.host, mac.slow = 1 * GB, 0.3
    asyncio.run(_with_manager(mac, way(mac, 4 * GB)))
    assert mac.gone == ["idle"]


def test_a_row_in_the_middle_of_its_prompt_gets_the_memory_too(mac):
    mac.add("mine", 6 * GB)
    mac.add("idle", 8 * GB)
    asked = []
    mac.ledger.other_models = mac.manager._other_models
    mac.ledger.unload_idle_models = lambda missing, least: asked.append(
        (missing(), least)
    )
    runner = BatchRunner(SimpleNamespace(language_model=object()), processor=None)
    runner.ledger = mac.ledger
    runner.weights_lease = lambda: mac.manager._entries["mine"].lease
    handle = SimpleNamespace(priority=0, terminal=False)
    row = SimpleNamespace(req=SimpleNamespace(handle=handle))
    assert runner._models_go_for(row, 3 * GB)
    assert asked == [(3 * GB, 3 * GB)]
    assert not runner._models_go_for(row, 9 * GB)  # not enough: refused as before
    row.models_asked_at = time.monotonic() - 2
    assert not runner._models_go_for(row, 3 * GB)
    handle.priority, row.models_asked_at = -1, 0.0
    assert not runner._models_go_for(row, 3 * GB)
    assert len(asked) == 1


def test_a_server_that_is_nearly_full_lets_a_request_in_if_an_idle_model_can_go(
    mac, monkeypatch
):
    monkeypatch.setattr(mac.ledger, "_working_set", lambda: CEILING)
    idle = mac.add("idle", 15 * GB + GB // 2)
    mac.ledger.other_models = mac.manager._other_models
    assert mac.ledger.pressure_refusal(1) is None
    idle.is_pinned = True
    assert mac.ledger.pressure_refusal(1) > 0.95


@pytest.mark.parametrize("others", [2, 0])
def test_a_load_that_leaves_no_room_for_a_request_tries_again_with_less(
    mac, monkeypatch, others
):
    """The weights fit and the first request did not: the load failed although an idle model could go."""
    mac.add("new", 4 * GB, loaded=False)
    for i in range(others):
        mac.add(f"idle{i}", (5 + i) * GB)
    tries = []

    async def load(entry, config):
        tries.append(mac.used)
        if mac.used > 6 * GB or not others:
            raise MemoryAdmissionError("'new' leaves no memory for a request")
        return Engine()

    monkeypatch.setattr(mac.manager, "_create_and_load_engine", load)
    if others:
        asyncio.run(mac.manager.get_engine("new"))
        assert mac.gone == ["idle0"] and len(tries) == 2
    else:
        with pytest.raises(MemoryAdmissionError, match="no memory for a request"):
            asyncio.run(mac.manager.get_engine("new"))
        assert len(tries) == 1


@pytest.mark.parametrize("who", ["agent", "in use", "idle"])
def test_a_batchs_load_that_leaves_no_room_is_told_to_come_back(mac, monkeypatch, who):
    """It was a 503 without Retry-After, and the batch line was lost (gpuq 1224-061655)."""
    mac.add("new", 4 * GB, loaded=False)
    mac.add("other", 8 * GB, active=who == "in use")
    if who == "agent":
        mac.manager.note_reply("other", 9_000, goes_on=True)

    async def load(entry, config):
        if mac.used:
            raise MemoryAdmissionError("'new' leaves no memory for a request")
        return Engine()

    monkeypatch.setattr(mac.manager, "_create_and_load_engine", load)

    async def main():
        token = current_priority.set(-1)
        try:
            await mac.manager.get_engine("new")
        finally:
            current_priority.reset(token)

    if who == "idle":  # as a load of background work always did
        asyncio.run(main())
        assert mac.gone == ["other"]
    else:
        with pytest.raises(MemoryBusyError, match="'other'") as e:
            asyncio.run(main())
        assert e.value.retry_after_s > 0 and mac.gone == []


def test_nobody_uses_a_reading_from_before_an_unload():
    """The real unload: the weights lease goes last, and whoever sees it gone reads the memory anew."""
    ledger = memory_ledger.get_ledger()
    manager = ModelManager(max_memory_bytes=None, kv_reserve_ratio=0.0)
    manager.register_model(
        "m", "/x/m", estimated_bytes=GB, model_type=ModelType.EMBEDDING
    )
    entry = manager._entries["m"]

    class Stops(Engine):
        async def stop(self):
            now, _, names = manager._other_models(None)
            assert (now, names) == (
                GB,
                "'m'",
            )  # not in the pool any more, its memory still is

    entry.is_loaded, entry.engine = True, Stops()
    lease = entry.lease = ledger.reserve("model:m", Kind.WEIGHTS, GB)
    before, seen = ma.HostAdmission._generation, []
    release = lease.release
    lease.release = lambda: seen.append(ma.HostAdmission._generation) or release()
    assert asyncio.run(manager.unload_model("m"))
    assert seen and seen[0] > before
    assert manager._other_models(None) == (0, 0, "")
