"""A model load is judged by the memory that is free, and waits for a model in use instead of failing."""

from __future__ import annotations

import asyncio
import contextvars
import itertools
import time
from types import SimpleNamespace

import pytest

from yunshu_engine import memory_ledger, model_manager
from yunshu_engine.memory_admission import HostMemory, MemoryBusyError
from yunshu_engine.memory_ledger import Kind, MemoryLedger
from yunshu_engine.model_manager import ModelManager, ModelType, lease_scope
from yunshu_engine.request_tracker import current_request_info
from yunshu_engine.serving.work_scheduler import Presence, WorkClass, current_class

GB = 1 << 30
TOTAL = 128 * GB


class Engine:
    def __init__(self, active=False):
        self.active = active
        self.stopped = False
        self.interactive = True  # the request that makes it active
        self.ended = 0

    def interactive_work(self):
        return self.active and self.interactive

    def end_background(self):
        self.ended += 1
        self.active = False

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


def test_no_model_goes_for_memory_the_cache_has_already_given_back(pool, monkeypatch):
    """What the cache drops is free only when the SSD has it; until then the load took an idle model as well."""
    pool.add("idle", 10 * GB, loaded=True)
    pool.add("image", 30 * GB)
    pool.free["host"] = 20 * GB
    coming = [12 * GB]
    monkeypatch.setattr(pool.ledger, "coming_bytes", lambda: coming[0])

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("image"))
        await asyncio.sleep(0.03)
        assert not load.done() and pool.gone == []
        coming[0], pool.free["host"] = 0, 32 * GB
        await asyncio.wait_for(load, 2)

    asyncio.run(main())
    assert pool.gone == []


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
    pool.add("chat", 40 * GB)
    pool.free["host"] = 20 * GB

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("chat"))
        await asyncio.sleep(0.03)
        assert presence.memory_wanted()
        busy.engine.active = False
        await asyncio.wait_for(load, 2)

    asyncio.run(main())
    assert not presence.memory_wanted()


def test_a_missing_slot_or_budget_is_no_lack_of_memory(pool, presence):
    """Background rows and outside jobs would end for nothing (review H68 B2)."""
    busy = pool.add("one", 10 * GB, loaded=True, active=True)
    pool.add("two", 10 * GB)
    pool.manager.max_models = 1

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("two"))
        await asyncio.sleep(0.03)
        assert not load.done() and not presence.memory_wanted()
        pool.manager.max_models = 0
        pool.free["host"] = 8 * GB  # the reason changes
        await asyncio.sleep(0.03)
        assert presence.memory_wanted()
        pool.free["host"] = 90 * GB
        pool.manager.max_models = 1
        await asyncio.sleep(0.03)
        assert not load.done() and not presence.memory_wanted()
        busy.engine.active = False
        await asyncio.wait_for(load, 2)

    asyncio.run(main())


async def _batch_line(pool, name, until):
    """A request of the background class that uses ``name`` until the event."""
    token = current_class.set(WorkClass(-1))
    try:
        with lease_scope():
            await pool.manager.get_engine(name)
            await until.wait()
    finally:
        current_class.reset(token)


@pytest.mark.parametrize("missing", ["budget", "slot", "memory"])
def test_background_work_does_not_keep_the_user_from_loading(pool, presence, missing):
    """Its rows are paused while the load waits: it never ended, and each try of the user was a 503 (review H68 B1)."""
    batch = pool.add("batch", 60 * GB, loaded=True, active=True)
    batch.engine.interactive = False
    pool.add("chat", 60 * GB if missing == "budget" else 30 * GB)
    if missing == "slot":
        pool.manager.max_models = 1
    if missing == "memory":
        pool.free["host"] = 20 * GB

    async def main():
        ended = asyncio.Event()
        batch.engine.end_background = ended.set  # its reply goes out, then its lease
        line = asyncio.create_task(_batch_line(pool, "batch", ended))
        await asyncio.sleep(0)
        batch.engine.active = False
        with presence.enter():
            await asyncio.wait_for(pool.manager.get_engine("chat"), 0.2)
        await line

    asyncio.run(main())
    assert pool.gone == ["batch"]


def test_background_rows_give_memory_up_before_their_model_goes(pool, presence):
    batch = pool.add("batch", 20 * GB, loaded=True, active=True)
    batch.engine.interactive = False
    pool.add("chat", 30 * GB)
    pool.free["host"] = 25 * GB
    holds = [True]
    presence.background_holds_memory = lambda: holds[0]

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("chat"))
        await asyncio.sleep(0.03)
        assert presence.memory_wanted() and not batch.engine.ended
        holds[0] = False  # the rows are back in the queue
        pool.free["host"] = 40 * GB
        await asyncio.wait_for(load, 2)

    asyncio.run(main())
    assert not batch.engine.ended and pool.gone == []


def test_work_of_the_user_on_a_model_is_never_ended(pool, presence):
    chat = pool.add("chat", 60 * GB, loaded=True)
    pool.add("image", 60 * GB)

    async def main():
        ended = asyncio.Event()
        line = asyncio.create_task(_batch_line(pool, "chat", ended))
        with lease_scope():
            await pool.manager.get_engine("chat")
            await asyncio.sleep(0)
            other = contextvars.Context().run(
                asyncio.create_task, pool.manager.get_engine("image")
            )
            with pytest.raises(MemoryBusyError):
                await other
        ended.set()
        await line

    asyncio.run(main())
    assert not chat.engine.ended and pool.gone == []


def test_a_request_does_not_wait_for_the_model_it_uses_itself(pool):
    pool.add("text", 60 * GB, loaded=True)
    pool.add("vision", 60 * GB)

    async def main():
        with lease_scope():
            await pool.manager.get_engine("text")
            with pytest.raises(MemoryError, match="this request uses") as err:
                await asyncio.wait_for(pool.manager.get_engine("vision"), 0.1)
        assert not isinstance(err.value, MemoryBusyError)

    asyncio.run(main())


@pytest.mark.parametrize("how", ["console", "client gone"])
def test_a_waiting_load_can_be_ended(pool, how):
    """The console's cancel answered "not loading", and a client that left still cost the other model its place."""
    pool.add("chat", 60 * GB, loaded=True, active=True)
    pool.add("image", 60 * GB)
    gone = []

    async def main():
        with lease_scope(lambda: bool(gone)):
            load = asyncio.create_task(pool.manager.get_engine("image"))
            await asyncio.sleep(0.03)
            if how == "console":
                assert pool.manager.cancel_load("image")
            else:
                gone.append(1)
            with pytest.raises(RuntimeError, match="cancelled"):
                await asyncio.wait_for(load, 0.2)
        assert not pool.manager.cancel_load("image")
        assert not pool.manager._cancelled_loads and not pool.manager._room_waiters
        pool.manager._entries["chat"].engine.active = False
        await pool.manager.get_engine("image")  # the next request loads it

    asyncio.run(main())


def test_a_background_load_waits_for_the_users_work_without_a_bound(pool, presence):
    pool.add("chat", 10 * GB, loaded=True)
    pool.add("batch", 95 * GB)

    async def main():
        token = current_class.set(WorkClass(-1))
        try:
            with presence.enter():
                load = asyncio.create_task(pool.manager.get_engine("batch"))
                await asyncio.sleep(0.5)  # longer than HOLD_MAX_S
                assert not load.done() and pool.gone == []
                assert not presence.memory_wanted()
            await asyncio.wait_for(load, 2)
        finally:
            current_class.reset(token)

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


def _idle_ours(pool, ours):
    """macOS would hand out the idle models' memory (``ours``) on top of what is free."""

    def read():
        mine = 0 if pool.gone else ours
        return HostMemory(
            TOTAL, pool.free["host"] + mine, 0, 1, pool.free["host"], mine
        )

    pool.ledger._read = pool.ledger.admission()._read = read


@pytest.mark.parametrize("new,gone", [(30, []), (47, []), (48, ["old"]), (59, ["old"])])
def test_a_load_that_would_push_most_of_an_idle_model_out_unloads_it(pool, new, gone):
    """Two idle models: the second load pushed the first one's weights into the compressor (B-542). Compressing a part is
    cheaper than loading all of it again; from 0.7 of its size on it is not."""
    pool.manager.max_memory_bytes = None
    pool.add("old", 40 * GB, loaded=True)
    pool.add("new", new * GB)
    pool.free["host"] = 20 * GB
    _idle_ours(pool, 40 * GB)
    asyncio.run(pool.manager.get_engine("new"))
    assert pool.gone == gone


def test_a_load_that_does_not_fit_takes_the_smallest_model_that_is_enough(pool):
    pool.add("big", 30 * GB, loaded=True, last=1.0)
    pool.add("small", 10 * GB, loaded=True, last=2.0)
    pool.add("new", 25 * GB)
    pool.free["host"] = 20 * GB
    asyncio.run(pool.manager.get_engine("new"))
    assert pool.gone == ["small"]


def test_a_model_goes_for_a_request_only_while_it_still_waits(pool):
    pool.add("old", 10 * GB, loaded=True, last=1.0)
    pool.add("chat", 10 * GB, loaded=True, active=True, last=0.0)

    def unload(missing, least=0):
        return asyncio.run(pool.manager.unload_idle_models(lambda: missing, least))

    assert unload(0) == []  # it was served, or has left, before the lock was free
    assert unload(11 * GB, 11 * GB) == []  # not enough: a model would go for nothing
    assert unload(6 * GB, None) == []
    assert unload(6 * GB) == ["old"]
    assert unload(1 * GB) == []  # the model in use stays


def test_a_model_that_goes_for_a_held_request_is_large_enough_for_sure(pool):
    """A part of the small model was in the reading already: it went, and the request was refused all the same."""
    pool.add("small", 6 * GB, loaded=True, last=1.0)
    pool.add("large", 20 * GB, loaded=True, last=2.0)
    unload = pool.manager.unload_idle_models
    # 5 are missing, and up to 8 of what was counted as room are our own
    assert asyncio.run(unload(lambda: 13 * GB, 5 * GB)) == ["large"]
    # all idle models are not enough to be sure: what may help goes rather than refusing the request
    assert asyncio.run(unload(lambda: 13 * GB, 5 * GB)) == ["small"]


def test_an_idle_model_that_may_be_moved_to_the_ssd_says_so(pool, caplog):
    """60 % of an idle model were compressed without a word, and its next chat took 9 s (review H92 F1)."""
    pool.manager.max_memory_bytes = None
    old = pool.add("old", 40 * GB, loaded=True, last=1.0)
    pool.add("kept", 5 * GB, loaded=True, pinned=True)
    busy = pool.add("busy", 5 * GB, loaded=True, active=True)
    pool.add("new", 44 * GB)
    pool.free["host"] = 20 * GB
    _idle_ours(pool, 40 * GB)
    asyncio.run(pool.manager.get_engine("new"))
    assert pool.gone == []
    note = pool.manager.taken_from(old)
    assert note["by"] == "loading new" and note["bytes_at_most"] == 24 * GB
    assert pool.manager.taken_from(pool.manager._entries["kept"])["bytes_at_most"] == (
        5 * GB
    )
    assert pool.manager.taken_from(busy) is None
    said = [r.message for r in caplog.records if "moved to the SSD" in r.message]
    assert len(said) == 1 and "24.0 GiB" in said[0] and "old, kept" in said[0]


def test_the_note_stays_until_a_minute_after_the_next_use(pool, monkeypatch):
    entry = pool.add("old", 40 * GB, loaded=True, last=1.0)
    # a request that runs already, and a third of the model missing
    asyncio.run(pool.manager.unload_idle_models(lambda: 13 * GB, None))
    assert pool.gone == []
    now = time.monotonic()
    assert pool.manager.taken_from(entry)["by"] == "a request"
    entry.last_access = now + 1  # the slow chat runs: that is when somebody asks why
    assert pool.manager.taken_from(entry) is not None
    monkeypatch.setattr(model_manager.time, "monotonic", lambda: now + 62)
    assert pool.manager.taken_from(entry) is None


def test_a_held_request_asks_for_idle_models(pool, monkeypatch):
    monkeypatch.setattr(MemoryLedger, "HOLD_MAX_S", 10.0)
    pool.free["host"] = 20 * GB
    asked = []

    def spare(missing, least):
        asked.append((missing(), least))
        pool.free["host"] = 60 * GB
        pool.ledger.admission().forget()

    pool.ledger.unload_idle_models = spare

    async def image(estimate):
        async with pool.ledger.request("image", estimate):
            pass

    asyncio.run(asyncio.wait_for(image(30 * GB), 4))
    assert len(asked) == 1 and asked[0][0] >= asked[0][1] >= 10 * GB
    asked.clear()
    pool.free["host"] = 20 * GB
    pool.ledger.admission().forget()
    token = current_class.set(WorkClass(-1))
    try:
        with pytest.raises(asyncio.TimeoutError):
            asyncio.run(asyncio.wait_for(image(30 * GB), 0.3))
    finally:
        current_class.reset(token)
    assert asked == []  # background work unloads nobody's model


def test_a_request_found_loaded_models_are_held_like_asked_ones(pool):
    """A Realtime session finds its chat model by looking: it could go between two turns (review H92)."""
    entry = pool.add("chat", 10 * GB, loaded=True)
    with lease_scope():
        assert pool.manager.hold_loaded(entry) and pool.manager.hold_loaded(entry)
        assert entry.leases == 1 and pool.manager._eviction_order() == []
        late = contextvars.copy_context()  # a task that outlives its request
    assert entry.leases == 0
    assert not pool.manager.hold_loaded(entry)  # outside a request
    assert not late.run(pool.manager.hold_loaded, entry)
    assert entry.leases == 0


# --- an agent runs its tools and comes back (B-113) ---------------------------------------------------------------


def _agent_at(pool, name, tokens=50_000):
    pool.manager.note_reply(name, tokens, goes_on=True)


def test_the_model_of_an_agent_that_runs_its_tools_goes_last(pool):
    pool.add("agent", 10 * GB, loaded=True, last=1.0)  # its long reply began before
    pool.add("other", 10 * GB, loaded=True, last=2.0)
    pool.add("image", 30 * GB)
    pool.free["host"] = 22 * GB
    _agent_at(pool, "agent")
    asyncio.run(pool.manager.get_engine("image"))
    assert pool.gone == ["other"]


def test_a_smaller_model_of_an_agent_is_not_the_smallest_loss(pool):
    pool.add("agent", 10 * GB, loaded=True)
    pool.add("other", 20 * GB, loaded=True)
    pool.free["host"] = 5 * GB

    def ask(least):
        return asyncio.run(pool.manager.unload_idle_models(lambda: 9 * GB, least))

    _agent_at(pool, "agent")
    assert ask(None) == []  # half of the other one: macOS may have that part
    assert ask(9 * GB) == ["other"]
    assert ask(9 * GB) == [
        "agent"
    ]  # nothing else is left, and the request cannot run without


@pytest.mark.parametrize(
    "sizes, host, need, limit",
    itertools.product(
        [(10, 10), (10, 40), (40, 10), (30, 30)],
        [2, 15, 25, 60],
        [15, 30, 60, 95],
        ["none", "slot"],
    ),
)
def test_a_person_loads_a_model_as_before(
    sizes, host, need, limit, monkeypatch, request
):
    """Admitted, held or refused as without the rule, and never with less memory given back."""

    def outcome(agents):
        pool = request.getfixturevalue("pool")
        pool.manager._entries.clear()
        pool.gone.clear()
        pool.ledger._leases.clear()
        pool.ledger._agent_turns.clear()
        pool.free["host"] = (host + sum(sizes)) * GB
        for i, size in enumerate(sizes):
            pool.add(f"m{i}", size * GB, loaded=True, last=float(i))
        pool.add("new", need * GB)
        pool.manager.max_models = 2 if limit == "slot" else 0
        for a in agents:
            _agent_at(pool, a)

        async def once():
            wait = model_manager._RoomWait()
            try:
                return await pool.manager._make_room(pool.manager._entries["new"], wait)
            except MemoryError:
                return "refused"

        said = asyncio.run(once())
        return said, pool.free["host"], len(pool.gone)

    said, free, _ = outcome(())
    for agents in (("m0",), ("m1",), ("m0", "m1")):
        now, now_free, _ = outcome(agents)
        assert now == said, agents
        assert said is not None or now_free >= min(free, need * GB), agents


def test_background_work_does_not_take_the_place_of_an_agents_model(pool):
    now = [100.0]
    pool.ledger._clock = lambda: now[0]
    pool.add("agent", 60 * GB, loaded=True)
    pool.add("batch", 60 * GB)
    _agent_at(pool, "agent")

    async def main():
        token = current_class.set(WorkClass(-1))
        try:
            load = asyncio.create_task(pool.manager.get_engine("batch"))
            await asyncio.sleep(0.4)  # past the bound of a load that waits for our work
            assert not load.done() and pool.gone == []
            now[0] += memory_ledger.AGENT_TURN_S  # it never came back
            await asyncio.wait_for(load, 2)
        finally:
            current_class.reset(token)

    asyncio.run(main())
    assert pool.gone == ["agent"]


def test_the_expectation_ends_with_the_answer_or_with_time(pool):
    now = [0.0]
    ledger = pool.ledger
    ledger._clock = lambda: now[0]
    entry = pool.add("chat", GB, loaded=True)
    back = lambda: pool.manager.expected_back_s(entry)  # noqa: E731
    say = pool.manager.note_reply
    assert back() == 0
    say("chat", 50_000, goes_on=True)  # the main agent
    now[0] = 5.0
    say("chat", 9_000, goes_on=True)  # its helper
    say("chat", 700, goes_on=False)  # a title
    assert back() == memory_ledger.AGENT_TURN_S
    say("chat", 10_000, goes_on=False)  # the helper is done, the main agent is not
    assert back() == memory_ledger.AGENT_TURN_S - 5
    say("chat", 51_000, goes_on=True)
    say("chat", 52_000, goes_on=False)
    assert back() == 0
    say("CHAT", 1_000, goes_on=True)  # the name as the client wrote it
    now[0] += memory_ledger.AGENT_TURN_S
    assert back() == 0
    say("nobody", 1, goes_on=True)
    assert set(ledger._agent_turns) == {"model:chat"}


@pytest.mark.parametrize(
    "tools, priority, cancelled, told",
    [
        (True, 0, False, [("chat", 700, True)]),
        (False, 0, False, [("chat", 700, False)]),
        (True, -1, False, []),
        (True, 0, True, []),
    ],
)
def test_the_gateway_tells_which_replies_called_tools(tools, priority, cancelled, told):
    from yunshu_gateway.x_yunshu import RequestInfo, _note_reply

    said = []
    manager = SimpleNamespace(
        note_reply=lambda model, n, goes_on: said.append((model, n, goes_on))
    )
    info = RequestInfo("r", "POST", "/v1/messages", model="chat")
    info.registry = SimpleNamespace(model_manager=manager)
    info.client_runs_tools, info.work = tools, WorkClass(priority)
    info.tool_calls_parsed = 3  # counts what the server ran as well
    _note_reply(info, {"prompt_tokens": 700, "cancelled": cancelled})
    assert said == told


def _call(kind, **more):
    return {"type": kind, "call_id": "c1", **more}


_RAN = {"type": "shell_call_output", "call_id": "c1", "output": []}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "path, ends, runs",
    [
        ("/v1/chat/completions", ["tool_calls"], True),
        ("/v1/chat/completions", ["stop"], False),
        ("/v1/chat/completions", ["length"], False),
        ("/v1/chat/completions", ["tool_calls", "stop"], False),  # the server ran them
        ("/v1/messages", ["tool_use"], True),
        ("/v1/messages", ["end_turn"], False),
        ("/v1/messages", ["tool_use", "end_turn"], False),
        ("/v1/responses", [[_call("function_call")]], True),
        ("/v1/responses", [[_call("shell_call")]], True),
        ("/v1/responses", [[_call("shell_call"), _RAN]], False),
        ("/v1/responses", [[{"type": "web_search_call"}, {"type": "message"}]], False),
        ("/v1/responses", [[_call("tool_search_call", execution="client")]], True),
        ("/v1/responses", [[_call("tool_search_call", execution="server")]], False),
    ],
)
def test_only_calls_the_client_runs_bring_it_back(path, ends, runs, stream):
    """A web search the server ran itself ended as "tools called" (review H94 P2d)."""
    from yunshu_gateway import x_yunshu

    info = x_yunshu.RequestInfo("r", "POST", path)
    kind = x_yunshu.dialect(path)
    token = current_request_info.set(info)
    try:
        for i, end in enumerate(ends):
            last = i == len(ends) - 1
            usage = {"usage": {"input_tokens": 1, "output_tokens": 1}}
            if kind == "chat":
                body = {"choices": [{"index": 0, "delta": {}, "finish_reason": end}]}
            elif kind == "anthropic":
                body = {"type": "message_delta", "delta": {"stop_reason": end}, **usage}
                if last and not stream:
                    body = {"type": "message", "stop_reason": end, **usage}
            else:
                body = {"object": "response", "output": end, **usage}
                if stream:
                    body = {"type": "response.completed", "response": body}
            if last and not stream:
                x_yunshu.stamp_body(info, kind, body)
            else:
                x_yunshu.stamp_event(body)
        if stream and kind == "chat":  # the usage chunk after the end says nothing
            x_yunshu.stamp_event({"choices": [], "usage": {"prompt_tokens": 1}})
    finally:
        current_request_info.reset(token)
    assert info.client_runs_tools is runs


def test_a_load_takes_the_place_of_weights_that_stayed_wired(pool, monkeypatch):
    """They are in no reading while they are wired: they are released first, and no model goes for what comes back."""
    monkeypatch.setattr(memory_ledger, "UNWIRE_S", 0.1)
    pool.add("chat", 40 * GB, loaded=True)
    pool.add("other", 30 * GB)
    pool.free["host"] = (
        29 * GB
    )  # 1 GB of the wired ones is needed too, macOS may compress that
    held = [True]

    def let_go():
        if held.pop() if held else False:
            asyncio.get_running_loop().call_later(
                0.05, lambda: pool.free.update(host=69 * GB)
            )
            return True
        return False

    monkeypatch.setattr(pool.ledger.idle(), "let_go", let_go)
    asyncio.run(pool.manager.get_engine("other"))
    assert not held and pool.gone == []


def test_a_load_beside_a_job_does_not_wait_for_weights_that_stay(pool, monkeypatch):
    """What the job needs would be taken from them (review H122)."""
    monkeypatch.setattr(
        pool.ledger.idle(), "let_go", lambda: pytest.fail("they protect the model")
    )
    pool.ledger.keep_weights(True, beside_job=True)
    pool.add("chat", 40 * GB, loaded=True)
    pool.add("other", 30 * GB)
    asyncio.run(pool.manager.get_engine("other"))
    pool.ledger.idle().close()


def test_a_picture_takes_the_place_of_wired_weights_before_any_model_goes(
    pool, monkeypatch
):
    """0.3 GiB were missing, and the idle chat model was asked to go for it (review H122, R1)."""
    monkeypatch.setattr(memory_ledger, "UNWIRE_S", 0.2)
    pool.free["host"] = 12 * GB
    held = [True]
    asked = []

    def let_go():
        if held:
            held.clear()
            asyncio.get_running_loop().call_later(
                0.1, lambda: pool.free.update(host=46 * GB)
            )
            return True
        return False

    monkeypatch.setattr(pool.ledger.idle(), "let_go", let_go)
    monkeypatch.setattr(
        pool.ledger, "unload_idle_models", lambda *a, **k: asked.append(a)
    )

    async def main():
        async with pool.ledger.request("picture", int(12.3 * GB)):
            return "ran"

    assert asyncio.run(asyncio.wait_for(main(), 5)) == "ran"
    assert not held and asked == []


def test_a_load_that_is_to_push_nothing_out_says_what_it_would_unload(pool):
    """A voice preview loads a model only when nothing has to go for it, or after a yes."""
    pool.add("chat", 60 * GB, loaded=True)
    pool.add("speech", 60 * GB)

    async def main():
        with model_manager.keeping_loaded():
            with pytest.raises(model_manager.WouldUnloadError) as err:
                await pool.manager.get_engine("speech")
        assert err.value.names == ["chat"] and pool.gone == []
        assert not pool.manager._entries["speech"].is_loading
        # asked again with the yes, it loads as any request does
        return await asyncio.wait_for(pool.manager.get_engine("speech"), 2)

    assert isinstance(asyncio.run(main()), Engine)
    assert pool.gone == ["chat"]
