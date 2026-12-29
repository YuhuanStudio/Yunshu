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
from yunshu_engine.serving.work_scheduler import Presence, WorkClass, current_class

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
    state = SimpleNamespace(used=0, late=0, cached=0, host=100 * GB, slow=0.0, gone=[])
    ledger = MemoryLedger(
        read=lambda: HostMemory(128 * GB, state.host, 0, 1),
        working_set=lambda: None,
        active_bytes=lambda: state.used,
        footprint=lambda: state.used + state.late + state.cached,
        submit=lambda fn: fn(),
    )
    monkeypatch.setattr(
        ledger, "ceiling_free", lambda: CEILING - state.used - state.late
    )
    monkeypatch.setattr(ledger, "reclaimable_bytes", lambda: state.cached)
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
        event.work = WorkClass(priority)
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
        token = current_class.set(WorkClass(-1))
        try:
            return await _with_manager(mac, work)
        finally:
            current_class.reset(token)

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


def _loads(mac, monkeypatch, *, needs=2 * GB, busy=False):
    """A stand-in for ``Engine.start``: the weights come in, then its test request, through the real ``_load_probe``."""
    from yunshu_engine.engine import Engine as Real

    reads, tests = [], []

    class Chat(Real):
        model_name = "new"

        async def _generate_vlm_runner_text(self, *a, **k):
            tests.append(mac.used)
            load = memory_ledger.current_load.get()
            load.first = needs
            if busy:  # it waited its 120 s beside running work
                raise MemoryBusyError("waited 120 s for memory", 5)
            if (short := needs - (CEILING - mac.used)) > 0:
                load.short = short
                raise MemoryAdmissionError("needs more")

        async def stop(self):
            mac.used -= 4 * GB

        def _probe_prompt_ids(self):
            return [1]

        def _runner_kwargs(self, **k):
            return k

    async def load(entry, config):
        reads.append(list(mac.gone))
        mac.used += entry.estimated_bytes
        await asyncio.sleep(0.02)
        engine = object.__new__(Chat)
        engine.__dict__.update(
            _tokenizer=object(), _batch_runner=object(), _model_path="/m"
        )
        await engine._load_probe()
        return Engine()

    monkeypatch.setattr(mac.manager, "_create_and_load_engine", load)
    mac.add("new", 4 * GB, loaded=False)
    return reads, tests


async def _four(mac, model="new"):
    return await asyncio.gather(
        *(mac.manager.get_engine(model) for _ in range(4)), return_exceptions=True
    )


def test_two_models_that_fit_stay_both(mac, monkeypatch):
    """1.4 GiB are left beside both, and the first request needs 0.6 (H97 S1)."""
    mac.add("old", 10 * GB + GB // 2)
    reads, tests = _loads(mac, monkeypatch, needs=6 * GB // 10)
    assert all(isinstance(e, Engine) for e in asyncio.run(_four(mac)))
    assert mac.gone == [] and reads == [[]] and len(tests) == 1


def test_what_the_first_request_lacks_goes_with_the_weights_in_memory(mac, monkeypatch):
    """The model was read twice: 4.7 GiB for nothing (gpuq 1224-061655)."""
    mac.add("small", 5 * GB)
    mac.add("big", 6 * GB)
    reads, tests = _loads(mac, monkeypatch)
    assert all(isinstance(e, Engine) for e in asyncio.run(_four(mac)))
    assert reads == [[]] and len(tests) == 2 and mac.gone == ["small"]


def test_no_file_is_read_for_a_load_that_cannot_get_its_room(mac, monkeypatch):
    """An idle voice session holds the place. Asked three times, 36 GiB were read three times (H97 S2)."""
    held = mac.add("held", 11 * GB)
    reads, _ = _loads(mac, monkeypatch)  # 1 GiB left beside it, 2 needed

    async def main():
        said = []
        with lease_scope():
            mac.manager.hold_loaded(held)
            for _ in range(3):
                try:
                    await contextvars.Context().run(
                        asyncio.create_task, mac.manager.get_engine("new")
                    )
                except MemoryBusyError as e:
                    said.append(e)
        assert len(said) == 3 and len(reads) == 1  # what it needs was not known before
        assert "'held'" in str(said[1]) and said[1].retry_after_s > 0
        await mac.manager.get_engine("new")  # the session is over
        assert mac.gone == ["held"] and len(reads) == 2

    asyncio.run(main())


def test_not_even_once_when_the_least_does_not_fit(mac, monkeypatch):
    held = mac.add("held", 11 * GB + 3 * GB // 4)
    reads, _ = _loads(mac, monkeypatch)

    async def main():
        with lease_scope():
            mac.manager.hold_loaded(held)
            with pytest.raises(MemoryBusyError, match="'held'"):
                await contextvars.Context().run(
                    asyncio.create_task, mac.manager.get_engine("new")
                )

    asyncio.run(main())
    assert reads == []


def test_a_first_request_that_needs_more_than_expected_takes_it_with_the_weights_in_memory(
    mac, monkeypatch
):
    """Four callers, one read, one model gone, four answers (H97 R1)."""
    for i in range(3):
        mac.add(f"idle{i}", (3 + i) * GB if i else 3 * GB)
    mac.manager._entries["idle2"].estimated_bytes  # noqa: B018
    # 12 GiB of others and nothing left: the smallest that gives 4 goes, the others stay
    reads, tests = _loads(mac, monkeypatch, needs=4 * GB)
    assert all(isinstance(e, Engine) for e in asyncio.run(_four(mac)))
    assert len(reads) == 1 and len(tests) == 2
    assert mac.gone == ["idle1"] and mac.manager.loaded_count == 3


def test_a_first_request_that_waited_in_vain_unloads_nothing(mac, monkeypatch):
    """Each of four callers unloaded one more idle model for it (H97 R1b)."""
    for i in range(4):
        mac.add(f"idle{i}", 2 * GB)
    reads, _ = _loads(mac, monkeypatch, busy=True)
    said = asyncio.run(_four(mac))
    assert [type(e) for e in said] == [MemoryBusyError] * 4
    assert {e.retry_after_s for e in said} == {5} and len(reads) == 1
    assert mac.gone == []


@pytest.mark.parametrize("others", [0, 6])
def test_a_load_that_can_never_serve_a_request_says_so_to_all(mac, monkeypatch, others):
    """13 of 16 GiB beside 4 of weights: with other models loaded it was "try again" (H97 S3)."""
    from yunshu_gateway.registry import EngineRegistry

    if others:
        mac.add("other", others * GB)
    reads, _ = _loads(mac, monkeypatch, needs=13 * GB)
    said = asyncio.run(_four(mac))
    assert {type(e) for e in said} == {MemoryAdmissionError} and len(reads) == 1
    assert "leaves no memory for a request" in str(said[0]) and mac.gone == []
    with pytest.raises(MemoryAdmissionError, match="even without the other models"):
        asyncio.run(mac.manager.get_engine("new"))
    assert len(reads) == 1  # known by now
    registry = object.__new__(EngineRegistry)
    registry.model_manager = SimpleNamespace(resolve_model_id=str)
    # the load's own plan says it with a plain MemoryError (gpuq 1224-083245: 503, "see the server log")
    for exc in (said[0], MemoryError("needs 9.3 GiB, 9.2 are available")):
        told = registry.resolution_error("new", exc)
        assert told.status_code == 507 and str(exc) in told.detail


def test_the_loads_own_plan_is_told_to_all_who_wait(mac, monkeypatch):
    mac.add("new", 4 * GB, loaded=False)

    async def load(entry, config):
        await asyncio.sleep(0.02)
        raise MemoryError("needs 9.3 GiB, 9.2 are available")

    monkeypatch.setattr(mac.manager, "_create_and_load_engine", load)
    said = asyncio.run(_four(mac))
    assert all(isinstance(e, MemoryError) and "9.3 GiB" in str(e) for e in said)
    assert not any(isinstance(e, MemoryBusyError) for e in said)


@pytest.mark.parametrize("who", ["agent", "in use", "idle"])
def test_a_batch_does_not_read_a_model_there_is_no_room_for(mac, monkeypatch, who):
    """It read 4.7 GiB and got a 503 without Retry-After."""
    mac.add("other", 11 * GB, active=who == "in use")
    if who == "agent":
        mac.manager.note_reply("other", 9_000, goes_on=True)
    reads, _ = _loads(mac, monkeypatch)

    async def main():
        token = current_class.set(WorkClass(-1))
        try:
            return await asyncio.wait_for(mac.manager.get_engine("new"), 1.6)
        finally:
            current_class.reset(token)

    if who == "idle":  # as a load of background work always did
        asyncio.run(main())
        assert mac.gone == ["other"] and len(reads) == 1
    elif who == "agent":  # it waits as long as the agent keeps coming back
        with pytest.raises(TimeoutError):
            asyncio.run(main())
        assert reads == [] and mac.gone == []
    else:
        with pytest.raises(MemoryBusyError) as e:
            asyncio.run(main())
        assert e.value.retry_after_s > 0 and reads == [] and mac.gone == []


def test_a_batchs_load_takes_no_model_an_agent_is_expected_back_at(mac, monkeypatch):
    """Inside the load, too: its first request needs more than the 1.5 GiB asked for before (H97, the defect nobody saw)."""
    mac.add("agents", 9 * GB)
    mac.manager.note_reply("agents", 9_000, goes_on=True)
    reads, _ = _loads(mac, monkeypatch, needs=4 * GB)

    async def main():
        token = current_class.set(WorkClass(-1))
        try:
            await mac.manager.get_engine("new")
        finally:
            current_class.reset(token)

    with pytest.raises(MemoryBusyError, match="'agents'"):
        asyncio.run(main())
    assert len(reads) == 1 and mac.gone == []
    asyncio.run(mac.manager.get_engine("new"))  # a person may
    assert mac.gone == ["agents"]


# --- whose model it is -------------------------------------------------------------------------------------------


def test_a_model_in_use_is_not_free_now(mac):
    mac.add("mine", 6 * GB)
    mac.add("busy", 3 * GB, active=True)
    leased = mac.add("leased", 2 * GB)
    mac.add("idle", GB)
    ask = mac.manager._other_models
    with lease_scope():
        mac.manager.hold_loaded(leased)
        other = contextvars.Context().run(ask, ("model:mine", None))
        assert other == (GB, 5 * GB, "'busy', 'leased', 'idle'")
        assert ask(("model:mine", None))[1] == 3 * GB  # its own is not waited for


@pytest.mark.parametrize("held", ["busy", "idle"])
def test_a_reply_does_not_wait_for_what_its_own_session_holds(mac, held):
    """The round driver asks from its own thread: 120 s, then a 503, for the session's own voice (H97 R3)."""
    mac.add("mine", 6 * GB)
    voice = mac.add("voice", 8 * GB, active=held == "busy")

    async def main():
        mac.manager.hold_loaded(voice)
        return await _chat(mac, 5 * GB)()

    t = time.monotonic()
    with pytest.raises(MemoryAdmissionError) as e:
        asyncio.run(_with_manager(mac, main))
    assert not isinstance(e.value, MemoryBusyError)
    assert time.monotonic() - t < 0.5 and mac.gone == []


@ways
@pytest.mark.parametrize("ends", [True, False])
def test_a_model_only_background_work_holds_gives_way_or_is_not_waited_for(
    mac, way, ends
):
    """Background rows stand still while a person waits: 120 s, then a 503 (H97 R4)."""
    mac.add("mine", 6 * GB)
    batch = mac.add("batch", 8 * GB)
    ended = asyncio.Event()
    if ends:
        batch.engine.active = True
        batch.engine.interactive_work = lambda: False
        batch.engine.end_background = lambda: (
            setattr(batch.engine, "active", False),
            ended.set(),
        )

    async def line():
        token = current_class.set(WorkClass(-1))
        try:
            with lease_scope():
                mac.manager.hold_loaded(batch)
                await ended.wait()
        finally:
            current_class.reset(token)

    async def main():
        task = asyncio.create_task(line())
        await asyncio.sleep(0.01)
        try:
            return await _with_manager(mac, way(mac, 5 * GB))
        finally:
            task.cancel()

    t = time.monotonic()
    if ends:
        assert asyncio.run(main()) == 10 * GB and mac.gone == ["batch"]
    else:
        with pytest.raises(MemoryAdmissionError) as e:
            asyncio.run(main())
        assert not isinstance(e.value, MemoryBusyError) and mac.gone == []
    assert time.monotonic() - t < 0.8


@ways
def test_memory_that_is_on_its_way_back_is_waited_for(mac, way):
    """1.5 GiB of freed buffers still counted for the process, and gone half a second later: a final 507 (gpuq
    1224-092053). No idle model goes for it either."""
    mac.add("mine", 6 * GB)
    mac.add("idle", 4 * GB)
    mac.late = 3 * GB

    async def main():
        work = asyncio.create_task(_with_manager(mac, way(mac, 5 * GB)))
        await asyncio.sleep(0.2)
        assert not work.done() and mac.gone == []
        mac.late = 0
        return await work

    asyncio.run(main())
    assert mac.gone == []


@ways
@pytest.mark.parametrize("idle", [True, False])
def test_what_does_not_come_back_is_waited_for_a_moment_only(
    mac, way, idle, monkeypatch
):
    monkeypatch.setattr(memory_ledger, "SETTLE_S", 0.3)
    mac.add("mine", 6 * GB)
    mac.add("other", 4 * GB, pinned=not idle)
    mac.late = 3 * GB
    t = time.monotonic()
    if idle:
        asyncio.run(_with_manager(mac, way(mac, 5 * GB)))
        assert mac.gone == ["other"]
    else:
        with pytest.raises(MemoryAdmissionError) as e:
            asyncio.run(_with_manager(mac, way(mac, 5 * GB)))
        assert not isinstance(e.value, MemoryBusyError)
    assert 0.25 < time.monotonic() - t < 1.5


@ways
def test_mlxs_own_cache_is_no_memory_on_its_way(mac, way):
    """It is counted as free already: what does not fit beside it is refused at once."""
    mac.add("mine", 6 * GB)
    mac.add("other", 7 * GB, pinned=True)
    mac.cached = 3 * GB
    t = time.monotonic()
    with pytest.raises(MemoryAdmissionError):
        asyncio.run(_with_manager(mac, way(mac, 5 * GB)))
    assert time.monotonic() - t < 0.6


@ways
def test_the_moment_is_counted_from_the_model_that_left_last(mac, way, monkeypatch):
    """The request has waited longer than that for the unload itself; what is late comes after it."""
    monkeypatch.setattr(memory_ledger, "SETTLE_S", 0.3)
    mac.add("mine", 6 * GB)
    mac.add("idle", 8 * GB)
    mac.slow = 0.5
    real = mac.manager._unload_model_locked

    async def unload(model_id, force=False):
        gone = await real(model_id)
        mac.late = int(1.5 * GB)
        mac.ledger.model_left()
        asyncio.get_running_loop().call_later(0.2, lambda: setattr(mac, "late", 0))
        return gone

    monkeypatch.setattr(mac.manager, "_unload_model_locked", unload)
    # fits once the late part is gone: 10 GiB are free then, 8.5 before
    assert asyncio.run(_with_manager(mac, way(mac, int(8.5 * GB)))) == 10 * GB
    assert mac.gone == ["idle"]


class _Process:
    """A process whose models leave its footprint ``late_s`` after MLX has let them go."""

    def __init__(self, monkeypatch, sizes, late=int(1.5 * GB), late_s=0.3):
        self.manager = ModelManager(max_memory_bytes=None, kv_reserve_ratio=0.0)
        self.active, self.late, self.events = sum(sizes.values()), 0, []
        monkeypatch.setattr(model_manager, "process_footprint", self.footprint)
        monkeypatch.setattr(model_manager.mx, "get_active_memory", lambda: self.active)
        for name, size in sizes.items():
            self.manager.register_model(
                name, "/x/" + name, estimated_bytes=size, model_type=ModelType.EMBEDDING
            )
            entry = self.manager._entries[name]
            entry.is_loaded, entry.engine = True, self._engine(size, late, late_s)
            entry.lease = SimpleNamespace(
                release=lambda name=name: self.events.append(name)
            )

    def footprint(self):
        return 2 * GB + self.active + self.late

    def _engine(self, size, late, late_s):
        process = self

        class Stops(Engine):
            async def stop(self):
                process.active -= size
                process.late += late

                def back():
                    process.late -= late

                asyncio.get_running_loop().call_later(late_s, back)

        return Stops()


@pytest.mark.parametrize("size", [4, 8, 36])
def test_an_unload_ends_when_its_memory_is_back(monkeypatch, size):
    """The next request is judged by the process, and the buffers leave it after MLX has let go: as late with a large
    model as with a small one."""
    process = _Process(monkeypatch, {"m": size * GB})
    assert asyncio.run(process.manager.unload_model("m"))
    assert process.late == 0 and process.events == ["m"]


def test_several_unloads_wait_once(monkeypatch):
    names = ["a", "b", "c", "d"]
    process = _Process(monkeypatch, dict.fromkeys(names, 4 * GB), late_s=60)
    manager = process.manager
    for name in names:
        manager._entries[name].last_access = 0.0
        manager._entries[name].keep_alive_s = 1.0
    waits = []

    async def settled():
        # A wait before every stop (or one per model) is observably wrong even
        # on a loaded machine: all four leases must be gone at the sole wait.
        waits.append((list(process.events), process.active, manager._footprint_goal))
        manager._footprint_goal = None

    monkeypatch.setattr(manager, "_settled", settled)
    assert sorted(asyncio.run(manager.check_ttl())) == names
    assert waits == [(names, 0, 2 * GB)]
    assert manager._footprint_goal is None


def test_several_unloads_are_all_waited_for(monkeypatch):
    names = ["a", "b", "c"]
    process = _Process(monkeypatch, dict.fromkeys(names, 4 * GB), late_s=0.4)
    for name in names:
        process.manager._entries[name].last_access = 0.0
        process.manager._entries[name].keep_alive_s = 1.0
    assert sorted(asyncio.run(process.manager.check_ttl())) == names
    assert process.late == 0


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("where", ["in the stop", "in the wait"])
def test_an_unload_ends_whole_when_its_caller_is_cancelled(monkeypatch, where, fails):
    """Its client left while the engine stops (its cache is written: seconds). Half gone, the model would count as not
    loaded while its weights stay, and no second unload would find it."""
    process = _Process(monkeypatch, {"m": 4 * GB}, late_s=60)
    manager, entry = process.manager, process.manager._entries["m"]
    stop, stopped = entry.engine.stop, []

    async def slow():
        if where == "in the stop":
            await asyncio.sleep(0.3)
        await stop()
        stopped.append(True)
        if fails:
            raise RuntimeError("the cache could not be written")

    entry.engine.stop = slow

    async def main():
        task = asyncio.create_task(manager.unload_model("m"))
        await asyncio.sleep(0.15)
        for _ in range(3):  # a server that shuts down cancels again
            task.cancel()
            await asyncio.sleep(0.01)
        assert manager._lock.locked() == (where == "in the stop")
        async with manager._lock:  # whoever comes next finds it gone, not half gone
            assert stopped and entry.engine is None and process.active == 0
            assert process.events == ["m"] and entry.lease is None
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert process.events == ["m"] and manager._footprint_goal is None


def test_a_request_in_the_turn_the_unload_begins_does_not_get_the_engine(monkeypatch):
    """The check that nobody uses the model and the end of its engine are one step for everybody else."""
    process = _Process(monkeypatch, {"m": 4 * GB}, late_s=0)
    manager, entry = process.manager, process.manager._entries["m"]
    seen = []

    async def main():
        loop = asyncio.get_running_loop()
        real = asyncio.ensure_future

        def ensure_future(work, **kw):  # whoever has the turn before the new task
            loop.call_soon(lambda: seen.append(entry.is_loaded))
            return real(work, **kw)

        monkeypatch.setattr(model_manager.asyncio, "ensure_future", ensure_future)
        await manager.unload_model("m")

    asyncio.run(main())
    assert seen and not any(seen)


def test_the_callers_own_cancel_goes_on_not_a_new_one(monkeypatch):
    process = _Process(monkeypatch, {"m": 4 * GB}, late_s=60)

    async def main():
        task = asyncio.create_task(process.manager.unload_model("m"))
        real = process.manager._entries["m"].engine.stop

        async def slow():
            await asyncio.sleep(0.1)
            await real()

        process.manager._entries["m"].engine.stop = slow
        await asyncio.sleep(0.02)
        task.cancel("who sent it")
        with pytest.raises(asyncio.CancelledError) as e:
            await task
        assert e.value.args == ("who sent it",)

    asyncio.run(main())


def test_a_scope_that_cancels_every_turn_takes_its_cancel_back_and_does_not_spin(
    monkeypatch,
):
    """Starlette ends a response through anyio, which cancels again and again until the task ends."""
    import anyio

    process = _Process(monkeypatch, {"m": 4 * GB}, late_s=0)
    manager, entry = process.manager, process.manager._entries["m"]
    real = entry.engine.stop

    async def slow():
        await asyncio.sleep(0.4)
        await real()

    entry.engine.stop = slow
    turns = []

    async def main():
        shield = asyncio.shield
        monkeypatch.setattr(model_manager.asyncio, "shield", lambda t: turns.append(1) or shield(t))  # fmt: skip
        with anyio.CancelScope() as scope:
            asyncio.get_running_loop().call_later(0.05, scope.cancel)
            await manager.unload_model("m")
            await asyncio.sleep(1)
            raise AssertionError("the scope was not cancelled")
        assert scope.cancelled_caught  # not a bare CancelledError for whoever is above
        assert entry.engine is None and process.events == ["m"]

    asyncio.run(main())
    assert len(turns) <= 2, f"waited anew {len(turns)} times"


def test_an_error_of_the_unload_itself_reaches_its_caller(monkeypatch):
    process = _Process(monkeypatch, {"m": 4 * GB})

    async def broken(entry, before):
        raise RuntimeError("no")

    monkeypatch.setattr(process.manager, "_stop_engine", broken)
    with pytest.raises(RuntimeError, match="no"):
        asyncio.run(process.manager.unload_model("m"))
    assert process.events == ["m"] and process.manager._footprint_goal is None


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
