"""A model load is judged by the memory that is free, and waits for a model in use instead of failing."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from yunshu_engine import memory_ledger, model_manager
from yunshu_engine.memory_admission import HostMemory, MemoryBusyError
from yunshu_engine.memory_ledger import Kind, MemoryLedger
from yunshu_engine.model_manager import ModelManager, ModelType
from yunshu_engine.request_tracker import current_priority, current_request_info
from yunshu_engine.serving.work_scheduler import Presence

GB = 1 << 30
TOTAL = 128 * GB


class Engine:
    def __init__(self, active=False):
        self.active = active
        self.stopped = False

    def has_active_requests(self):
        return self.active

    async def stop(self):
        self.stopped = True


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(model_manager, "ROOM_POLL_S", 0.005)
    monkeypatch.setattr(model_manager, "IDLE_WAIT_S", 0.03)
    monkeypatch.setattr(MemoryLedger, "HOLD_MAX_S", 0.3)


@pytest.fixture
def presence(monkeypatch):
    fresh = Presence()
    monkeypatch.setattr(model_manager, "PRESENCE", fresh)
    monkeypatch.setattr(memory_ledger, "PRESENCE", fresh)
    return fresh


@pytest.fixture
def pool(monkeypatch, presence):
    """A manager whose engines are stubs, on a Mac with ``free["host"]`` bytes left; an unload gives them back."""
    free = {"host": 100 * GB}
    ledger = MemoryLedger(
        read=lambda: HostMemory(TOTAL, free["host"], 0, 1),
        working_set=lambda: None,
        active_bytes=lambda: 0,
        submit=lambda fn: fn(),
    )
    monkeypatch.setattr(ledger, "ceiling_free", lambda: None)
    monkeypatch.setattr(ledger, "reclaimable_bytes", lambda: 0)
    ledger.admission().reserve = 6 * GB
    monkeypatch.setattr(model_manager, "get_ledger", lambda: ledger)
    manager = ModelManager(max_memory_bytes=100 * GB, kv_reserve_ratio=0.0)

    async def create(entry, config):
        entry_free.append(free["host"])
        free["host"] -= entry.estimated_bytes
        return Engine()

    async def unload(model_id, force=False):
        entry = manager._entries[model_id]
        if entry.engine.has_active_requests() or entry.leases:
            return False
        entry.is_loaded, entry.engine = False, None
        entry.lease.release()
        entry.lease = None
        free["host"] += entry.estimated_bytes
        gone.append(model_id)
        return True

    entry_free: list[int] = []
    gone: list[str] = []
    monkeypatch.setattr(manager, "_create_and_load_engine", create)
    monkeypatch.setattr(manager, "_unload_model_locked", unload)

    def add(name, size, *, loaded=False, active=False, pinned=False, last=0.0):
        manager.register_model(
            name, "/x/" + name, estimated_bytes=size, model_type=ModelType.LLM
        )
        entry = manager._entries[name]
        entry.is_pinned, entry.last_access = pinned, last
        if loaded:
            entry.is_loaded, entry.engine = True, Engine(active)
            entry.lease = ledger.reserve(f"model:{name}", Kind.WEIGHTS, size)
            free["host"] -= size
        return entry

    return SimpleNamespace(
        manager=manager, ledger=ledger, free=free, add=add, gone=gone
    )


def test_a_load_waits_until_the_model_in_use_is_free(pool):
    """It was refused at once (B-048)."""
    busy = pool.add("chat", 60 * GB, loaded=True, active=True)
    pool.add("image", 60 * GB)

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("image"))
        await asyncio.sleep(0.05)
        assert not load.done() and pool.gone == []
        assert not pool.manager._lock.locked()  # others still get their models
        assert await pool.manager.get_engine("chat") is busy.engine
        busy.engine.active = False
        return await asyncio.wait_for(load, 2)

    assert isinstance(asyncio.run(main()), Engine)
    assert pool.gone == ["chat"]


def test_a_load_held_too_long_ends_as_busy(pool, presence):
    pool.add("chat", 60 * GB, loaded=True, active=True)
    pool.add("image", 60 * GB)
    with pytest.raises(MemoryBusyError, match="in use") as err:
        asyncio.run(pool.manager.get_engine("image"))
    assert err.value.retry_after_s > 0
    assert not presence.memory_wanted()
    assert pool.manager._entries["image"].load_error is None


def test_what_never_fits_is_refused_at_once_and_evicts_nothing(pool):
    pool.add("pinned", 60 * GB, loaded=True, pinned=True)
    pool.add("idle", 20 * GB, loaded=True)
    pool.add("big", 60 * GB)
    with pytest.raises(MemoryError, match="pinned models") as err:
        asyncio.run(pool.manager.get_engine("big"))
    assert not isinstance(err.value, MemoryBusyError)
    assert pool.gone == []


def test_every_slot_pinned_is_refused_and_one_in_use_is_waited_for(pool):
    pool.manager.max_models = 1
    chat = pool.add("chat", 10 * GB, loaded=True, pinned=True)
    pool.add("image", 10 * GB)
    with pytest.raises(MemoryError, match="model slot"):
        asyncio.run(pool.manager.get_engine("image"))
    chat.is_pinned, chat.engine.active = False, True

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("image"))
        await asyncio.sleep(0.03)
        chat.engine.active = False
        await asyncio.wait_for(load, 2)

    asyncio.run(main())
    assert pool.gone == ["chat"]


def test_a_long_turns_memory_counts_against_a_load(pool):
    """The budget looked at the sum of the weights only (B-045)."""
    pool.add("chat", 36 * GB, loaded=True, active=True, pinned=True)
    pool.add("image", 30 * GB)
    pool.free["host"] = 40 * GB
    turn = pool.ledger.reserve("chat", Kind.WORKSPACE, 25 * GB)

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("image"))
        await asyncio.sleep(0.05)
        assert not load.done()
        turn.release()
        await asyncio.wait_for(load, 2)

    asyncio.run(main())


def test_caches_go_before_models_and_only_once(pool, monkeypatch):
    pool.add("idle", 10 * GB, loaded=True)
    pool.add("image", 30 * GB)
    pool.free["host"] = 20 * GB
    asked = []

    async def reclaim(want):
        asked.append(want)
        pool.free["host"] += 12 * GB
        return 12 * GB

    monkeypatch.setattr(pool.ledger, "evictable_bytes", lambda: 12 * GB)
    monkeypatch.setattr(pool.ledger, "areclaim", reclaim)
    asyncio.run(pool.manager.get_engine("image"))
    assert asked == [10 * GB] and pool.gone == []


def test_idle_models_make_room_least_recently_used_first(pool):
    pool.add("new", 10 * GB, loaded=True, last=2.0)
    pool.add("old", 10 * GB, loaded=True, last=1.0)
    pool.add("image", 30 * GB)
    pool.free["host"] = 22 * GB
    asyncio.run(pool.manager.get_engine("image"))
    assert pool.gone == ["old"]


def test_memory_other_programs_hold_delays_a_load_but_does_not_refuse_it(pool):
    """A small Mac with a browser open loaded its model before; macOS makes the room."""
    pool.add("chat", 9 * GB)
    pool.free["host"] = 5 * GB
    assert isinstance(asyncio.run(pool.manager.get_engine("chat")), Engine)


def test_a_loading_models_weights_are_a_promise(pool, monkeypatch):
    pool.add("chat", 30 * GB)
    seen = []
    create = pool.manager._create_and_load_engine

    async def watched(entry, config):
        seen.append((pool.ledger.committed_bytes(), pool.ledger.working()))
        return await create(entry, config)

    monkeypatch.setattr(pool.manager, "_create_and_load_engine", watched)
    asyncio.run(pool.manager.get_engine("chat"))
    assert seen == [(30 * GB, True)]
    assert pool.ledger.committed_bytes() == 0 and not pool.ledger.working()


def test_a_failed_load_leaves_no_promise(pool, monkeypatch):
    pool.add("chat", 30 * GB)

    async def broken(entry, config):
        raise RuntimeError("damaged")

    monkeypatch.setattr(pool.manager, "_create_and_load_engine", broken)
    with pytest.raises(RuntimeError, match="damaged"):
        asyncio.run(pool.manager.get_engine("chat"))
    assert pool.ledger.committed_bytes() == 0


def test_a_waiting_interactive_load_takes_background_memory(pool, presence):
    busy = pool.add("batch", 60 * GB, loaded=True, active=True)
    pool.add("chat", 60 * GB)

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("chat"))
        await asyncio.sleep(0.03)
        assert presence.memory_wanted()
        busy.engine.active = False
        await asyncio.wait_for(load, 2)

    asyncio.run(main())
    assert not presence.memory_wanted()


def test_a_background_load_waits_for_the_users_work_without_a_bound(pool, presence):
    pool.add("chat", 10 * GB, loaded=True)
    pool.add("batch", 95 * GB)

    async def main():
        token = current_priority.set(-1)
        try:
            with presence.enter():
                load = asyncio.create_task(pool.manager.get_engine("batch"))
                await asyncio.sleep(0.5)  # longer than HOLD_MAX_S
                assert not load.done() and pool.gone == []
                assert not presence.memory_wanted()
            await asyncio.wait_for(load, 2)
        finally:
            current_priority.reset(token)

    asyncio.run(main())
    assert pool.gone == ["chat"]


def test_a_cancelled_request_stops_waiting(pool):
    pool.add("chat", 60 * GB, loaded=True, active=True)
    pool.add("image", 60 * GB)
    info = SimpleNamespace(cancel_requested=False)

    async def main():
        token = current_request_info.set(info)
        try:
            load = asyncio.create_task(pool.manager.get_engine("image"))
            await asyncio.sleep(0.03)
            info.cancel_requested = True
            with pytest.raises(RuntimeError, match="cancelled"):
                await asyncio.wait_for(load, 0.2)
        finally:
            current_request_info.reset(token)

    asyncio.run(main())


@pytest.mark.parametrize(
    "pinned,active,verdict",
    [(True, True, "wont_fit"), (False, True, "tight"), (False, False, "tight")],
)
def test_the_preview_says_what_the_load_does(pool, pinned, active, verdict):
    pool.add("chat", 60 * GB, loaded=True, pinned=pinned, active=active)
    pool.add("image", 60 * GB)
    fit = pool.manager.fit_check("image")
    assert fit["verdict"] == verdict
    assert fit["would_evict"] == (["chat"] if not (pinned or active) else [])


def test_a_busy_load_keeps_its_retry_answer():
    from yunshu_gateway.registry import EngineRegistry

    with pytest.raises(MemoryBusyError):
        EngineRegistry().resolution_error("m", MemoryBusyError("held", 5))
