"""A model load is never judged against itself, and its weights are promised or in memory, not both and not neither."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from types import SimpleNamespace

import pytest

from yunshu_engine import memory_admission as ma
from yunshu_engine import memory_ledger as ml
from yunshu_engine import model_manager
from yunshu_engine.batch_runner import BatchRunner
from yunshu_engine.memory_admission import (
    HELD_MAX_S,
    HostAdmission,
    HostMemory,
    MemoryBusyError,
)
from yunshu_engine.memory_ledger import Kind, MemoryLedger, current_load, run_load
from yunshu_engine.mlx_executor import get_mlx_executor
from yunshu_engine.model_manager import ModelManager, ModelType

GB = 1 << 30
WEIGHTS, RESERVE = 16 * GB, 4 * GB


class Mac:
    """``free`` bytes for all, and how a load takes them: MLX counts a buffer at once, the pages come as they are read."""

    def __init__(self, free, clock=time.monotonic):
        self.free, self.active = free, 0
        self.ledger = MemoryLedger(
            read=lambda: HostMemory(64 * GB, self.free, 0, 1),
            working_set=lambda: None,
            active_bytes=lambda: self.active,
            submit=lambda fn: fn(),
            clock=clock,
        )
        self.ledger.ceiling_free = lambda: None
        self.ledger.reclaimable_bytes = lambda: 0
        self.ledger.admission().reserve = RESERVE

    def allocate(self, n):
        self.active += n

    def fault(self, n):
        self.free -= n

    def give_back(self, n):
        self.active -= n
        self.fault(-n)

    def seen_free(self):
        """What a request of somebody else may take now."""
        host = self.ledger.admission()
        promised = self.ledger.committed_bytes()
        return host.available() - promised


# --- the promise -------------------------------------------------------------------------------------------------


def _open(ledger, nbytes=WEIGHTS):
    return ledger.loading("load:m", nbytes, lambda why: None)


def test_the_whole_promise_stands_while_the_files_are_read_and_goes_in_one_step():
    """16 GiB of weights on 24 free: nobody ever sees more than the 8 that will be left."""
    now = [0.0]
    mac = Mac(24 * GB, clock=lambda: now[0])
    runner = HostAdmission(
        read=lambda: HostMemory(64 * GB, mac.free, 0, 1), clock=lambda: now[0]
    )
    seen = []

    def look():
        seen.append(mac.seen_free() // GB)
        seen.append((runner.available() - mac.ledger.committed_bytes()) // GB)
        now[0] += 0.1  # a reading lives 0.5 s

    def read():
        look()
        mac.allocate(WEIGHTS)  # MLX has all buffers, not a page of them is read
        look()
        for _ in range(4):
            mac.fault(4 * GB)
            look()
            assert lease.nbytes == WEIGHTS
        return "model"

    with _open(mac.ledger) as lease:
        look()
        assert lease.read(read) == "model"
        assert lease.nbytes == 0
        look()
        assert seen[-2:] == [8, 8]
    look()
    assert max(seen) == 8 and seen[-2:] == [8, 8]


def test_what_grows_beside_the_load_is_not_taken_for_weights():
    """A picture decoded in another thread, pages the system marks inactive (review H96, R2 and R3)."""
    mac = Mac(40 * GB)

    def read():
        mac.allocate(WEIGHTS)
        mac.fault(WEIGHTS)
        mac.fault(3 * GB)  # not MLX's
        assert lease.nbytes == WEIGHTS

    with _open(mac.ledger) as lease:
        lease.read(read)
        assert lease.nbytes == 0
        assert mac.seen_free() == 21 * GB


def test_weights_that_stay_lazy_stay_promised():
    mac = Mac(40 * GB)

    def read():
        mac.allocate(10 * GB)
        mac.fault(10 * GB)

    with _open(mac.ledger) as lease:
        lease.read(read)
        mac.allocate(5 * GB)  # another model's work after the job is not the load's
        mac.fault(5 * GB)
        assert lease.nbytes == 6 * GB
        assert mac.ledger.committed_bytes(load=lease) == 0
    assert mac.ledger.committed_bytes() == 0


def test_a_lazy_array_has_no_buffer_until_it_is_evaluated(tmp_path):
    """What ``LoadLease.read`` relies on, with MLX itself."""
    mx = pytest.importorskip("mlx.core")
    n = 32 << 20
    path = str(tmp_path / "w.safetensors")
    mx.save_safetensors(path, {k: mx.ones((n,), dtype=mx.uint8) for k in "ab"})
    ledger = MemoryLedger()
    mx.clear_cache()
    kept = {}

    def read():
        kept.update(mx.load(path))
        mx.eval(kept["a"])

    with _open(ledger, 2 * n) as lease:
        lease.read(read)
        assert n <= lease.nbytes <= n + (1 << 20)
        mx.eval(kept["b"])
        assert n <= lease.nbytes


def test_a_job_that_fails_hands_nothing_over():
    mac = Mac(40 * GB)

    def read():
        mac.allocate(WEIGHTS)
        raise RuntimeError("damaged")

    with _open(mac.ledger) as lease:
        with pytest.raises(RuntimeError):
            lease.read(read)
        assert lease.nbytes == WEIGHTS


def test_a_load_closed_from_another_context_leaves_no_promise():
    """The clean-up of an abandoned coroutine: the reset raised, and 16 GiB stayed promised for good (H96 R1)."""
    mac = Mac(40 * GB)

    async def load():
        with _open(mac.ledger):
            await asyncio.sleep(0)

    c = load()
    contextvars.copy_context().run(c.send, None)
    assert mac.ledger.committed_bytes() == WEIGHTS
    contextvars.copy_context().run(c.close)
    assert mac.ledger.committed_bytes() == 0 and not mac.ledger.working()


def test_a_request_after_the_load_is_nobodys_exception():
    mac = Mac(40 * GB)
    with _open(mac.ledger) as lease:
        assert current_load.get() is lease
    assert current_load.get() is None


def test_a_job_of_the_queue_reads_the_promises_first():
    """A load that ends between the two would show its memory as free (H96 R7)."""
    mac = Mac(30 * GB)
    ledger = mac.ledger
    order = []
    host, committed = ledger.admission().host, ledger.committed_bytes
    ledger.admission().host = lambda: order.append("host") or host()
    ledger.committed_bytes = lambda *a, **k: (
        order.append("promise") or committed(*a, **k)
    )
    ledger.background_room()
    assert order == ["promise", "host"]


# --- the job on its thread ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("on_mlx", [True, False])
def test_only_the_mlx_threads_job_hands_over_before_the_end(on_mlx):
    mac = Mac(40 * GB)

    def read():
        mac.allocate(WEIGHTS)
        mac.fault(WEIGHTS)
        return "model"

    async def main():
        with _open(mac.ledger) as lease:
            assert await run_load(get_mlx_executor(), read, on_mlx=on_mlx) == "model"
            return lease.nbytes

    assert asyncio.run(main()) == (0 if on_mlx else WEIGHTS)
    assert mac.ledger.committed_bytes() == 0


@pytest.mark.parametrize("began", [True, False])
def test_a_cancelled_job_holds_the_promise_only_if_it_runs(began):
    """Cancelled before its turn, it never runs and the promise goes at once; taken by the thread, it stays (H96 R5)."""
    mac = Mac(40 * GB)
    go, inside = threading.Event(), threading.Event()

    def block():
        inside.set()
        assert go.wait(5)

    async def main():
        if not began:
            other = get_mlx_executor().submit(block)

        async def load():
            with _open(mac.ledger):
                await run_load(get_mlx_executor(), block if began else lambda: None)

        task = asyncio.create_task(load())
        await asyncio.to_thread(inside.wait, 5)
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert mac.ledger.committed_bytes() == (WEIGHTS if began else 0)
        go.set()
        if not began:
            other.result(5)
        await asyncio.get_running_loop().run_in_executor(get_mlx_executor(), int)

    asyncio.run(main())
    assert mac.ledger.committed_bytes() == 0


def _bare(cls, **state):
    engine = object.__new__(cls)
    engine.__dict__.update(state)
    return engine


@pytest.mark.parametrize("kind", ["chat", "media gpu", "media cpu"])
def test_the_engines_report_their_load(monkeypatch, kind):
    from yunshu_engine.engine import Engine
    from yunshu_engine.modality_engine import ModalityEngine

    seen = []

    async def spy(executor, fn, *, on_mlx=True):
        seen.append((fn.__name__, on_mlx))
        raise RuntimeError("far enough")

    monkeypatch.setattr(ml, "run_load", spy)

    class Chat(Engine):
        def load(self):
            raise AssertionError

        async def _dispose_failed_start(self, after_load=False):
            pass

    class Media(ModalityEngine):
        def _load_sync(self):
            raise AssertionError

    if kind == "chat":
        start = _bare(Chat, _model=None, _executor=None).start()
    else:
        place = SimpleNamespace(device=kind.split()[1])
        start = _bare(Media, _executor=None, placement=place)._load_async()
    with pytest.raises(RuntimeError, match="far enough"):
        asyncio.run(start)
    assert seen == [("load" if kind == "chat" else "_load_sync", kind != "media cpu")]


# --- the test request in the round driver's admission, without an engine -------------------------------------------


def _runner(mac):
    r = BatchRunner(SimpleNamespace(language_model=object()), processor=None)
    r.ledger = mac.ledger
    gate = ma.MemoryGate(
        kv_per_token=0,
        act_per_token=0,
        reserve_bytes=RESERVE,
        read=lambda: HostMemory(64 * GB, mac.free, 0, 1),
    )
    gate.estimate = lambda n, max_tokens: GB // 2
    r.memory_gate = gate
    return r


def _ask(runner, *, held_s=0.0):
    job = runner._new_job([1, 2, 3], max_tokens=2, cancel_event=threading.Event())
    if held_s:
        job.mem_held_at = time.perf_counter() - held_s
    return job, runner._memory_wait(job, [])


def test_the_round_driver_knows_whose_load_a_request_belongs_to():
    """Red in a second without the real engine: the weights are in, 5 GiB are left."""
    mac = Mac(5 * GB)
    runner = _runner(mac)
    with _open(mac.ledger) as lease:
        job, held = _ask(runner)
        assert job.load is lease and not held
        other, held = contextvars.Context().run(_ask, runner)
        assert other.load is None and held
    job, held = _ask(runner)
    assert job.load is None and not held


def test_a_loads_own_request_gives_up_after_the_time_a_load_may_wait():
    mac = Mac(5 * GB)
    runner = _runner(mac)
    beside = mac.ledger.reserve("image", Kind.WORKSPACE, 3 * GB)
    said = []
    limit = mac.ledger.HOLD_MAX_S
    assert limit < HELD_MAX_S / 2
    with mac.ledger.loading("load:m", WEIGHTS, said.append):
        assert _ask(runner, held_s=limit - 5)[1]
        assert "test request waits for memory" in said[-1]
        with pytest.raises(MemoryBusyError, match="waited 12. s") as e:
            _ask(runner, held_s=limit + 5)
        assert e.value.retry_after_s > 0
    assert _ask(runner, held_s=limit + 5)[1]  # anybody else's goes on waiting
    beside.release()


@pytest.mark.parametrize("why", ["busy", "broken"])
def test_the_client_is_told_why_the_test_request_gave_up(monkeypatch, why):
    """It was "failed to load; see the server log", without Retry-After (H96 R4)."""
    from yunshu_engine.engine import Engine
    from yunshu_gateway.registry import EngineRegistry

    stopped = []

    class Chat(Engine):
        model_name = "m"

        async def _generate_vlm_runner_text(self, *a, **k):
            raise (
                MemoryBusyError("waited 120 s for memory", 5)
                if why == "busy"
                else (ValueError("no such kernel"))
            )

        async def stop(self):
            stopped.append(1)

        def _probe_prompt_ids(self):
            return [1]

        def _runner_kwargs(self, **k):
            return k

    engine = _bare(Chat, _tokenizer=object(), _batch_runner=object(), _model_path="/m")
    with pytest.raises(Exception) as e:  # noqa: PT011
        asyncio.run(engine._load_probe())
    assert stopped
    registry = _bare(
        EngineRegistry, model_manager=SimpleNamespace(resolve_model_id=str)
    )
    if why == "busy":
        assert isinstance(e.value, MemoryBusyError) and e.value.retry_after_s == 5
        assert "Loading 'm'" in str(e.value) and "waited 120 s" in str(e.value)
        with pytest.raises(MemoryBusyError):
            registry.resolution_error("m", e.value)
    else:
        assert "no such kernel" in str(e.value)
        assert registry.resolution_error("m", e.value).status_code == 503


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
        await run_load(get_mlx_executor(), self.load)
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
    pool.add("m", 2 * GB)  # small: the unload waits for MLX to give bigger ones back
    pool.mac.free = 2 * GB + RESERVE + GB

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
        await asyncio.sleep(0.6)  # a new reading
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
        await asyncio.sleep(0.6)  # a new reading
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


def test_a_load_behind_another_ends_when_its_client_leaves(pool, monkeypatch, caplog):
    """It has no limit of its own: a big model in front may take minutes to read. It says so again and again."""
    monkeypatch.setattr(model_manager, "WAIT_LOG_S", 0.05)
    first = pool.add("first")
    pool.add("second", 2 * GB)
    first.go.clear()
    gone = []

    async def main():
        a = asyncio.create_task(pool.manager.get_engine("first"))
        while not first.inside.is_set():
            await asyncio.sleep(0.005)
        with model_manager.lease_scope(lambda: bool(gone)):
            b = asyncio.create_task(pool.manager.get_engine("second"))
            await asyncio.sleep(1.2)  # past the limit of a wait for room here
            assert not b.done()
            gone.append(1)
            with pytest.raises(RuntimeError, match="cancelled"):
                await asyncio.wait_for(b, 1)
        first.go.set()
        await asyncio.wait_for(a, 5)

    with caplog.at_level(logging.WARNING):
        asyncio.run(main())
    assert caplog.text.count("Loading 'second' waits: 'first' is being loaded") > 3
    assert pool.manager._entries["second"].waits_for is None


def test_everybody_who_waits_for_a_load_hears_why_it_was_given_up(pool, monkeypatch):
    pool.add("m")
    began = asyncio.Event()

    async def busy(entry, config):
        began.set()
        await asyncio.sleep(0.02)
        raise MemoryBusyError("Loading 'm': its test request waited 120 s", 5)

    monkeypatch.setattr(pool.manager, "_create_and_load_engine", busy)

    async def main():
        a = asyncio.create_task(pool.manager.get_engine("m"))
        await began.wait()
        b = asyncio.create_task(pool.manager.get_engine("m"))
        return await asyncio.gather(a, b, return_exceptions=True)

    both = asyncio.run(main())
    assert [type(e) for e in both] == [MemoryBusyError] * 2
    assert both[1].retry_after_s == 5 and "test request" in str(both[1])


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
                with pytest.raises(MemoryBusyError, match="test request waited"):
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
