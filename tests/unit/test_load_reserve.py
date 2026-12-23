"""A model load is never judged against itself, and its weights are promised or in memory, not both and not neither."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from types import SimpleNamespace

import pytest

from yunshu_engine import memory_ledger as ml
from yunshu_engine import model_manager
from yunshu_engine.memory_admission import (
    HOST_TTL_S,
    HostAdmission,
    HostMemory,
    MemoryBusyError,
)
from yunshu_engine.memory_ledger import Kind, MemoryLedger, current_load, part_of_load
from yunshu_engine.mlx_executor import get_mlx_executor
from yunshu_engine.model_manager import ModelManager, ModelType

GB = 1 << 30
WEIGHTS, RESERVE = 16 * GB, 4 * GB


class Mac:
    """``free`` bytes for all, and how a load takes them: MLX counts a buffer at once, the pages come as they are read."""

    def __init__(self, free, clock=time.monotonic):
        self.free, self.active, self.process = free, 0, 0
        self.ledger = MemoryLedger(
            read=lambda: HostMemory(64 * GB, self.free, 0, 1),
            working_set=lambda: None,
            active_bytes=lambda: self.active,
            footprint=lambda: self.process,
            submit=lambda fn: fn(),
            clock=clock,
        )
        self.ledger.ceiling_free = lambda: None
        self.ledger.reclaimable_bytes = lambda: 0
        self.ledger.admission().reserve = RESERVE

    def allocate(self, n):
        self.active += n

    def fault(self, n):
        self.process += n
        self.free -= n

    def give_back(self, n):
        self.active -= n
        self.fault(-n)

    def seen_free(self):
        """What a request of somebody else may take now."""
        host = self.ledger.admission()
        promised = self.ledger.committed_bytes()
        return host.available() - promised


def _says(log):
    return lambda why: log.append(why)


# --- the promise -------------------------------------------------------------------------------------------------


def test_weights_are_promised_until_a_reading_shows_them_and_not_after():
    """16 GiB of weights on 24 free: 8 stay for others at every moment, never 24 (missed) and never -8 (counted twice)
    for longer than a reading lives."""
    now = [0.0]
    mac = Mac(24 * GB, clock=lambda: now[0])
    seen = []

    def look():
        seen.append(mac.seen_free() // GB)

    def settle():
        look()
        now[0] += HOST_TTL_S
        look()

    with mac.ledger.loading("load:m", WEIGHTS, lambda why: None) as lease:
        look()
        with lease.on_thread():
            settle()
            mac.allocate(WEIGHTS)  # MLX has all buffers, not a page of them is read
            settle()
            assert lease.nbytes == WEIGHTS
            for _ in range(4):
                mac.fault(4 * GB)
                now[0] += 0.01
                # the last reading is older than the pages, and so is the promise
                settle()
        assert lease.nbytes == 0
        settle()
    look()
    assert max(seen) == 8 and seen[-1] == 8
    assert (
        min(seen) >= 4
    )  # between two readings a part may count twice, on the safe side


def test_a_reading_from_before_the_end_of_a_load_is_not_used_after_it():
    """The load ends within a reading's life: the promise is gone and the old reading shows the memory as free."""
    now = [0.0]
    mac = Mac(24 * GB, clock=lambda: now[0])
    runner = HostAdmission(
        read=lambda: HostMemory(64 * GB, mac.free, 0, 1), clock=lambda: now[0]
    )
    with mac.ledger.loading("load:m", WEIGHTS, lambda why: None) as lease:
        assert mac.seen_free() == 8 * GB and runner.available() == 24 * GB
        with lease.on_thread():
            mac.allocate(WEIGHTS)
            mac.fault(WEIGHTS)
        now[0] += HOST_TTL_S / 10
        assert mac.seen_free() <= 8 * GB
    assert mac.seen_free() == 8 * GB
    assert runner.available() == 8 * GB  # the host of another model, too


def test_what_the_job_did_not_bring_in_stays_promised_to_others():
    now = [0.0]
    mac = Mac(40 * GB, clock=lambda: now[0])
    with mac.ledger.loading("load:m", WEIGHTS, lambda why: None) as lease:
        with lease.on_thread():
            mac.allocate(10 * GB)
            mac.fault(10 * GB)
        mac.allocate(5 * GB)  # another model's work after the job is not the load's
        mac.fault(5 * GB)
        lease.nbytes  # noqa: B018 - a look
        now[0] += HOST_TTL_S
        assert lease.nbytes == 6 * GB
        assert mac.ledger.committed_bytes(load=lease) == 0


@pytest.mark.parametrize("free", [1, 5, 9, 30])
def test_the_loads_own_request_is_judged_as_if_nothing_else_worked(free):
    """The weights are in, ``free`` GiB are left: enough once, not for weights and reserve once more."""
    mac = Mac(free * GB)

    async def ask():
        async with mac.ledger.request("probe", GB // 2):
            return True

    async def main():
        with mac.ledger.loading("load:m", WEIGHTS, lambda why: None):
            own = await asyncio.wait_for(ask(), 2)
            token = current_load.set(None)  # somebody else's request
            try:
                other = mac.ledger.admit("other", GB // 2)
            finally:
                current_load.reset(token)
            return own, other

    own, other = asyncio.run(main())
    assert own
    # for others the load is work, and its weights are still to come
    assert other.admit is (free * GB - WEIGHTS - RESERVE > GB // 2)


def test_two_loads_are_not_each_others_exception():
    mac = Mac(64 * GB)
    ledger = mac.ledger
    with (
        ledger.loading("load:a", WEIGHTS, lambda why: None) as a,
        ledger.loading("load:b", 2 * GB, lambda why: None) as b,
    ):
        assert current_load.get() is b
        assert ledger.committed_bytes(load=b) == WEIGHTS
        assert ledger.committed_bytes(load=a) == 2 * GB
        assert ledger.working(load=b) and ledger.working(load=a)
    assert not ledger.working() and ledger.committed_bytes() == 0


# --- the manager -------------------------------------------------------------------------------------------------


class Model:
    """Loads on the real MLX thread, then sends itself one request, as ``Engine._load_probe`` does."""

    mac: Mac
    size = WEIGHTS

    def __init__(self, name, *, media=False):
        self.name, self.media, self.probed = name, media, False
        self.go, self.inside = threading.Event(), threading.Event()
        self.fails = self.probe_fails = False
        self.go.set()

    def load(self):
        self.mac.allocate(self.size)
        self.inside.set()
        assert self.go.wait(5)
        self.mac.fault(self.size)
        if self.fails:
            self.mac.give_back(self.size)
            raise RuntimeError("damaged")

    async def start(self):
        await asyncio.get_running_loop().run_in_executor(
            get_mlx_executor(), part_of_load(self.load)
        )
        if self.probe_fails:
            self.mac.give_back(self.size)
            raise RuntimeError("load probe: no such kernel")
        async with self.mac.ledger.request(f"probe:{self.name}", GB // 2):
            self.probed = True

    async def stop(self):
        self.mac.give_back(self.size)

    def has_active_requests(self):
        return False


@pytest.fixture
def pool(monkeypatch):
    mac = Mac(WEIGHTS + RESERVE + GB)
    ended = []
    drop = ml.LoadLease._drop

    def counted(self):
        if self._ledger is not None:
            ended.append(self.owner)
        drop(self)

    monkeypatch.setattr(ml.LoadLease, "_drop", counted)
    monkeypatch.setattr(model_manager, "get_ledger", lambda: mac.ledger)
    monkeypatch.setattr(model_manager, "ROOM_POLL_S", 0.01)
    monkeypatch.setattr(MemoryLedger, "HOLD_MAX_S", 1.0)
    manager = ModelManager(max_memory_bytes=None, kv_reserve_ratio=0.0)
    models = {}

    async def create(entry, config):
        engine = models[entry.model_id]
        await engine.start()
        return engine

    monkeypatch.setattr(manager, "_create_and_load_engine", create)

    def add(name, size=WEIGHTS):
        manager.register_model(
            name, "/x/" + name, estimated_bytes=size, model_type=ModelType.LLM
        )
        models[name] = m = Model(name)
        m.mac, m.size = mac, size
        return m

    return SimpleNamespace(manager=manager, mac=mac, add=add, ended=ended)


def _left(pool):
    return [lz.owner for lz in pool.mac.ledger._leases if lz.kind == Kind.WORKSPACE]


def test_a_model_whose_weights_fit_once_but_not_twice_loads(pool):
    """The load waited for itself for 600 s and failed (gpuq 1224-014530)."""
    m = pool.add("m")
    asyncio.run(asyncio.wait_for(pool.manager.get_engine("m"), 5))
    assert m.probed and pool.manager._entries["m"].is_loaded
    assert pool.ended == ["load:m"] and _left(pool) == []


def test_it_loads_again_after_an_unload(pool):
    pool.add("m")

    async def main():
        for _ in range(2):
            await asyncio.wait_for(pool.manager.get_engine("m"), 5)
            assert await pool.manager.unload_model("m")

    asyncio.run(main())
    assert pool.ended == ["load:m"] * 2 and pool.mac.active == 0


def test_a_second_load_and_a_request_in_the_middle_see_the_memory_taken(pool, caplog):
    first = pool.add("first")
    pool.add("second", 2 * GB)
    pool.mac.free = WEIGHTS + RESERVE + 4 * GB
    first.go.clear()
    second = pool.manager._entries["second"]

    async def main():
        a = asyncio.create_task(pool.manager.get_engine("first"))
        while not first.inside.is_set():
            await asyncio.sleep(0.005)
        b = asyncio.create_task(pool.manager.get_engine("second"))
        await asyncio.sleep(HOST_TTL_S + 0.1)
        # MLX counts the first one's buffers already, nothing of them is read: 24 GiB look free, 8 are
        assert pool.mac.seen_free() <= 8 * GB
        assert not pool.mac.ledger.admit("chat", 5 * GB).admit
        assert pool.mac.ledger.admit("chat", 3 * GB).admit
        assert second.waits_for == "'first' is being loaded"
        assert not b.done()
        first.go.set()
        await asyncio.wait_for(asyncio.gather(a, b), 5)
        assert second.waits_for is None

    with caplog.at_level(logging.WARNING):
        asyncio.run(main())
    assert "Loading 'second' waits: 'first' is being loaded" in caplog.text
    assert sorted(pool.ended) == ["load:first", "load:second"]
    assert _left(pool) == [] and pool.mac.free == RESERVE + 2 * GB


@pytest.mark.parametrize("how", ["job", "probe"])
def test_a_load_that_fails_ends_its_promise_once(pool, how):
    m = pool.add("m")
    m.fails, m.probe_fails = how == "job", how == "probe"
    with pytest.raises(RuntimeError, match="damaged" if how == "job" else "kernel"):
        asyncio.run(asyncio.wait_for(pool.manager.get_engine("m"), 5))
    assert pool.ended == ["load:m"] and _left(pool) == []
    m.fails = m.probe_fails = False
    asyncio.run(asyncio.wait_for(pool.manager.get_engine("m"), 5))
    assert m.probed and pool.ended == ["load:m"] * 2


def test_a_cancelled_load_keeps_its_promise_until_the_thread_is_done(pool):
    """The caller leaves; the thread goes on reading 16 GiB, and nobody may take them for free."""
    m = pool.add("m")
    m.go.clear()

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("m"))
        while not m.inside.is_set():
            await asyncio.sleep(0.005)
        load.cancel()
        await asyncio.sleep(HOST_TTL_S + 0.1)
        assert pool.ended == [] and pool.mac.seen_free() <= RESERVE + GB
        m.go.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(load, 5)

    asyncio.run(main())
    assert pool.ended == ["load:m"] and _left(pool) == []


def test_a_load_that_really_waits_says_for_what_and_not_for_600_seconds(pool, caplog):
    """For its room, beside another model's running work (its test request: the last test here)."""
    pool.add("m")
    other = pool.mac.ledger.reserve("image", Kind.WORKSPACE, 2 * GB)
    # room for the weights and the reserve, not for the other work besides
    said = []

    async def main():
        load = asyncio.create_task(pool.manager.get_engine("m"))
        while not load.done():
            if why := pool.manager._entries["m"].waits_for:
                said.append(why)
            await asyncio.sleep(0.01)
        return load

    with caplog.at_level(logging.WARNING):
        load = asyncio.run(main())
    with pytest.raises((MemoryBusyError, RuntimeError)):
        load.result()
    other.release()
    assert said and "GiB" in said[0]
    assert "Loading 'm' waits:" in caplog.text
    assert pool.manager._entries["m"].waits_for is None


# --- a real engine -----------------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.xdist_group("metal-serve")
@pytest.mark.parametrize("beside", [False, True])
def test_a_real_engine_passes_its_own_load(monkeypatch, beside, caplog):
    """The round driver's admission with the real load probe. ``beside``: another model's work runs, and the probe waits
    for that, says so, and gives up after ``HOLD_MAX_S``."""
    mx = pytest.importorskip("mlx.core")
    from tests.support.cpu_models import build_qwen3_dir, qwen_vocab_gguf, session_dir

    if qwen_vocab_gguf() is None:
        pytest.skip("Qwen vocab GGUF absent: run `python -m tests.support.cpu_models`")
    monkeypatch.setenv("YUNSHU_MEMORY_RESERVE_GB", "4")
    ledger = MemoryLedger()
    monkeypatch.setattr(ml, "_ledger", ledger)
    monkeypatch.setattr(MemoryLedger, "HOLD_MAX_S", 1.0)
    # as after the load of 16 GiB of weights: 6 GiB free, the reserve once, the weights not again
    monkeypatch.setattr(
        HostAdmission, "host", lambda self: HostMemory(32 * GB, 6 * GB, 0, 1)
    )
    monkeypatch.setattr(ledger, "load_shortfall", lambda n, **k: 0)
    manager = ModelManager(max_memory_bytes=None, kv_reserve_ratio=0.0)
    path = build_qwen3_dir(session_dir("load-reserve-qwen3"))
    manager.register_model(
        "tiny", str(path), estimated_bytes=WEIGHTS, model_type=ModelType.LLM
    )
    other = ledger.reserve("image", Kind.WORKSPACE, 3 * GB) if beside else None
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)

    async def main():
        engine = await asyncio.wait_for(manager.get_engine("tiny"), 60)
        await manager.unload_model("tiny", force=True)
        return engine

    try:
        with caplog.at_level(logging.WARNING):
            if beside:
                with pytest.raises(RuntimeError, match="waited"):
                    asyncio.run(main())
                assert "Loading 'tiny' waits: its test request" in caplog.text
            else:
                assert asyncio.run(main()) is not None
                assert "held in queue" not in caplog.text
    finally:
        mx.set_default_device(previous)
        if other is not None:
            other.release()
    assert ledger.committed_bytes() == 0 and not ledger.working()
