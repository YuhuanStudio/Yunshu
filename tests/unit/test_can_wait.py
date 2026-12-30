"""The user says of a request that it can wait, or that it is wanted now again, while it waits or runs (B-123)."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tests.support.gateway_registry import registry as engine_registry
from tests.support.vlm_runner_batching_support import FakeDriver
from tests.support.vlm_runner_batching_support import runner as _runner  # noqa: F401
from yunshu_engine import batch_runner as vbr
from yunshu_engine import settings
from yunshu_engine.engine_work import run_sliced, run_stepped
from yunshu_engine.request_tracker import current_request_info, get_request_tracker
from yunshu_engine.serving import work_scheduler
from yunshu_engine.serving.lease_scope import lease_scope
from yunshu_engine.serving.one_at_a_time import OneAtATime
from yunshu_engine.serving.work_scheduler import Presence, WorkClass, current_class
from yunshu_gateway import modality_metrics, x_yunshu
from yunshu_gateway.middleware.auth import AuthMiddleware
from yunshu_gateway.routers.yunshu import requests as requests_router
from yunshu_gateway.routers.yunshu import status as status_router
from yunshu_gateway.security import key_store


@pytest.fixture(autouse=True)
def presence(monkeypatch):
    fresh = Presence()
    fresh.YIELD_EVERY_S = 0.0
    for module in (work_scheduler, vbr, x_yunshu):
        monkeypatch.setattr(module, "PRESENCE", fresh)
    monkeypatch.setattr(work_scheduler, "TURN_POLL_S", 0.005)
    monkeypatch.setattr(vbr, "MOVE_EVERY_S", 0.0)
    return fresh


# ── the one object ──────────────────────────────────────────────────────


def test_a_change_counts_for_everything_that_serves_the_request(presence):
    info = x_yunshu.RequestInfo("r", "POST", "/v1/chat/completions")
    tokens = current_request_info.set(info), current_class.set(info.work)
    try:
        gen = get_request_tracker().register("g", "m")
        entry = SimpleNamespace(leases=0, holders=[])
        with lease_scope() as scope, info.work.served():
            scope.add(entry)
            assert presence.interactive_present() and not scope.background()
            info.work.lower("user")
            assert not presence.interactive_present()
            assert scope.background() and gen.cancel_event.work.background
            assert work_scheduler.background_now()
            info.work.change(0)
            assert presence.interactive_present() and not scope.background()
            assert info.work.reason is None
        assert not presence.interactive_present()
    finally:
        get_request_tracker().unregister("g")
        current_request_info.reset(tokens[0])
        current_class.reset(tokens[1])


def test_a_finished_request_that_is_changed_counts_for_nobody(presence):
    work = WorkClass()
    with work.served():
        work.lower("user")
    work.change(0)
    assert not presence.interactive_present()


# ── rows ────────────────────────────────────────────────────────────────


@pytest.fixture
def runner(_runner, presence):  # noqa: F811
    _runner._background_driver = FakeDriver()
    presence.add_runner(_runner)
    return _runner


def job(runner, tokens=4):
    event = threading.Event()
    event.work = WorkClass()
    made = vbr._Job(
        ids=[1, 2], max_tokens=tokens, greedy=True, sampling=None, use_draft=False, logprobs=False,
        top_logprobs=0, processors=[], prompt_kwargs={}, salt=None, seed=None, cancel_event=event,
        stats=vbr.RunStats(),
    )  # fmt: skip
    runner._submit(made)
    return made


def drive(runner, n=1):
    for _ in range(n):
        runner._drive_slice(resubmit=False)


def test_a_running_reply_stops_at_once_and_goes_on_where_it_was(runner):
    long, chat = job(runner, 6), job(runner, 3)
    drive(runner, 2)
    long.cancel_event.work.lower("user")
    drive(runner)
    assert (long.stats.generated, chat.stats.generated) == (2, 3)
    drive(runner, 4)
    assert long.stats.generated == 6 and long.terminal
    assert [long.out.get()[0] for _ in range(6)] == [1, 2, 3, 4, 5, 6]


def test_a_paused_reply_that_is_wanted_again_runs_beside_the_other(runner):
    long, chat = job(runner, 6), job(runner, 6)
    drive(runner)
    long.cancel_event.work.lower("user")
    drive(runner, 2)
    assert (long.stats.generated, chat.stats.generated) == (1, 3)
    long.cancel_event.work.change(0)
    drive(runner, 2)
    assert (long.stats.generated, chat.stats.generated) == (3, 5)
    assert long.driver is runner.driver


def test_a_waiting_request_waits_and_starts_when_it_is_wanted(runner):
    chat, other = job(runner, 9), job(runner, 9)
    other.cancel_event.work.lower("user")
    drive(runner, 2)
    assert (chat.stats.generated, other.stats.generated) == (2, 0)
    assert other.stats.queue_reason == "background"
    other.cancel_event.work.change(0)
    drive(runner)
    assert (chat.stats.generated, other.stats.generated) == (3, 1)
    assert other.stats.queue_reason is None


def test_without_room_for_the_copy_the_row_runs_on_and_moves_later(runner, monkeypatch):
    long, chat = job(runner, 9), job(runner, 9)
    drive(runner)
    free = [10]
    runner.memory_gate = SimpleNamespace(available=lambda: free[0])
    monkeypatch.setattr(runner, "_memory_wait", lambda job, active: False)
    monkeypatch.setattr(runner, "_shed_under_pressure", lambda: None)
    monkeypatch.setattr(FakeDriver, "moving_bytes", lambda self, handle: 100)
    long.cancel_event.work.lower("user")
    drive(runner)
    assert long.stats.generated == 2 and long.driver is runner.driver
    free[0] = 100
    drive(runner, 2)
    assert long.stats.generated == 2 and long.driver is runner._background_driver
    free[0] = 10
    # wanted again without room: its driver runs for it, it does not wait for itself
    long.cancel_event.work.change(0)
    drive(runner)
    assert (long.stats.generated, chat.stats.generated) == (3, 5)


def test_the_queued_tokens_of_all_are_out_before_a_row_is_moved(runner, monkeypatch):
    """The move may fail; a token read for it and not handed out is missing in the middle of somebody's reply."""
    from yunshu_engine.round_driver.driver import Event

    long, chat = job(runner, 5), job(runner, 5)
    drive(runner)
    runner.driver.queued = [Event(chat, 77, None, None)]
    out = []

    def broken(self, handle, to):
        out.extend(x[0] for x in list(chat.out.queue))
        raise RuntimeError("no")

    monkeypatch.setattr(FakeDriver, "hand_over", broken)
    long.cancel_event.work.lower("user")
    drive(runner)
    assert out == [101, 77]


def test_a_device_failure_in_a_move_ends_nobody(runner, monkeypatch):
    long, chat = job(runner, 5), job(runner, 5)
    drive(runner)

    def broken(self, handle, to):
        rows = [r for r in self.rows if r[0].handle is handle]
        self.rows = [r for r in self.rows if r not in rows]
        to.recovery.paused += [SimpleNamespace(req=r[0], row=r) for r in rows]
        raise RuntimeError("[METAL] Command buffer execution failed: Caused GPU Timeout Error")  # fmt: skip

    monkeypatch.setattr(FakeDriver, "hand_over", broken)
    long.cancel_event.work.lower("user")
    drive(runner, 9)
    assert len(runner.driver.recovery.seen) == 1  # the rows beside it are brought back
    assert long.stats.generated == chat.stats.generated == 5


def test_a_client_that_changes_it_at_every_step_moves_it_once_a_second(
    runner, monkeypatch
):
    monkeypatch.setattr(vbr, "MOVE_EVERY_S", 60.0)
    moves = []
    real = FakeDriver.hand_over
    monkeypatch.setattr(FakeDriver, "hand_over", lambda self, h, to: moves.append(1) or real(self, h, to))  # fmt: skip
    long, chat = job(runner, 30), job(runner, 12)
    drive(runner)
    for i in range(10):
        long.cancel_event.work.change(-1 if i % 2 == 0 else 0)
        drive(runner)
    assert len(moves) == 1
    drive(runner, 40)
    assert long.stats.generated == 30 and chat.stats.generated == 12


def test_a_row_wanted_again_within_the_second_goes_on_and_then_comes_back_by_itself(
    runner, monkeypatch
):
    """Nobody asks a second time."""
    monkeypatch.setattr(vbr, "MOVE_EVERY_S", 0.2)
    long, chat = job(runner, 10**6), job(runner, 10**6)
    drive(runner)
    long.cancel_event.work.lower("user")
    drive(runner)
    assert long.driver is runner._background_driver
    long.cancel_event.work.change(0)
    drive(runner, 3)
    assert long.driver is runner._background_driver
    assert long.stats.generated == 4, "it runs on where it is"
    time.sleep(0.21)
    drive(runner, 2)
    assert long.driver is runner.driver and long.stats.generated == 6
    assert chat.stats.generated == 7


def test_the_time_it_stood_still_is_no_speed_of_its_own(runner, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(vbr.time, "perf_counter", lambda: now[0])
    long, chat = job(runner, 4), job(runner, 3)

    def tick(n):
        for _ in range(n):
            drive(runner)
            now[0] += 1.0

    tick(2)
    long.cancel_event.work.lower("user")
    tick(4)
    st = long.stats
    assert st.generated == 4 and chat.stats.generated == 3
    assert st.itl_max == 1.0 and st.stood_s == 1.0
    assert st.decode_s == 3.0 and st.t_last - st.t_first == 4.0


def test_a_failed_move_fails_that_request_alone(runner, monkeypatch):
    long, chat = job(runner, 5), job(runner, 5)
    drive(runner)

    def broken(self, handle, to):
        raise RuntimeError("no")

    monkeypatch.setattr(FakeDriver, "hand_over", broken)
    long.cancel_event.work.lower("user")
    drive(runner, 4)
    assert long.terminal and chat.stats.generated == 5
    items = []
    while not long.out.empty():
        items.append(long.out.get())
    assert isinstance(items[-1], RuntimeError)
    assert not runner._driver_jobs


# ── pictures, speech, clips ─────────────────────────────────────────────


class _Engine:
    async def run_on_mlx(self, fn, *args, workspace=0):
        await asyncio.sleep(0)
        return fn(*args)


def _picture(log, n=6):
    def steps():
        for i in range(n):
            log.append(i)
            yield
        return "picture"

    return steps


async def _until(condition):
    for _ in range(400):
        if condition():
            return
        await asyncio.sleep(0.002)
    raise AssertionError("it never came")


def test_a_picture_stops_between_two_steps_and_goes_on(presence):
    async def main():
        work, log = WorkClass(), []
        current_class.set(work)
        with work.served():
            task = asyncio.create_task(run_stepped(_Engine(), _picture(log, 200), slice_ms=40))  # fmt: skip
            await _until(lambda: len(log) > 3)
            with presence.enter():
                work.lower("user")
                await _until(lambda: work.waits)
                at = len(log)
                await asyncio.sleep(0.05)
                assert len(log) == at
                assert x_yunshu.waits_for_interactive(work)["queue_reason"] == "background"  # fmt: skip
            assert await task == "picture"
        assert log == list(range(200)) and not work.waits

    asyncio.run(main())


def test_a_list_stops_between_two_slices(presence):
    async def main():
        current_class.set(WorkClass(-1))
        done = []
        with presence.enter():
            task = asyncio.create_task(run_sliced(_Engine(), lambda xs: done.extend(xs) or xs, range(5), slice_ms=1))  # fmt: skip
            await asyncio.sleep(0.03)
            assert done == []
        assert await task == list(range(5))

    asyncio.run(main())


def test_a_paused_picture_ends_when_its_client_leaves(presence):
    async def main():
        current_class.set(WorkClass(-1))
        gone = threading.Event()
        with presence.enter():
            task = asyncio.create_task(run_stepped(_Engine(), _picture([]), slice_ms=40, cancel_event=gone))  # fmt: skip
            await asyncio.sleep(0.02)
            gone.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)

    asyncio.run(main())


@pytest.mark.parametrize("needs", ["the place", "memory"])
def test_a_picture_others_wait_for_does_not_stand_still(presence, needs):
    """Each would wait for the other for ever."""

    async def main():
        place, log = OneAtATime(), []

        async def picture(work, log):
            current_class.set(work)
            with work.served():
                async with place:
                    return await run_stepped(_Engine(), _picture(log), slice_ms=40)

        with presence.enter():
            first = asyncio.create_task(picture(WorkClass(-1), log))
            await asyncio.sleep(0.03)
            assert log == []
            if needs == "memory":
                with presence.hold():
                    assert await asyncio.wait_for(first, 1) == "picture"
                return
            second = asyncio.create_task(picture(WorkClass(), []))
            assert await asyncio.wait_for(asyncio.gather(first, second), 1) == ["picture"] * 2  # fmt: skip

    asyncio.run(main())


def test_the_place_goes_to_interactive_requests_first():
    async def main():
        place, order = OneAtATime(), []

        async def one(name, priority):
            current_class.set(WorkClass(priority))
            async with place:
                order.append(name)
                await asyncio.sleep(0.01)

        tasks = [asyncio.create_task(one(*x)) for x in (("a", 0), ("later", -1), ("left", 0), ("b", 0), ("c", 0))]  # fmt: skip
        await asyncio.sleep(0.005)
        tasks[2].cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        assert order == ["a", "b", "c", "later"]
        async with asyncio.timeout(1), place:
            pass

    asyncio.run(main())


def test_the_place_is_passed_on_by_one_who_leaves_as_it_gets_it():
    async def main():
        place = OneAtATime()

        async def one():
            async with place:
                pass

        await place.__aenter__()
        leaves = asyncio.create_task(one())
        await asyncio.sleep(0)
        stays = asyncio.create_task(one())
        await asyncio.sleep(0)
        await place.__aexit__()
        leaves.cancel()
        await asyncio.wait_for(stays, 1)

    asyncio.run(main())


# ── the route ───────────────────────────────────────────────────────────


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "user_config_path", lambda: tmp_path / "config.toml")
    for name in settings.REGISTRY:
        monkeypatch.delenv(name, raising=False)
    settings.clear_overrides()
    key_store.configure(tmp_path / "keys.json")
    store = key_store.get_store()
    (a, a_key), (_, b_key) = store.create("a", ["infer"]), store.create("b", ["infer"])
    _, admin = store.create("root", ["admin"])
    app = FastAPI()
    app.state.registry = engine_registry()
    app.add_middleware(AuthMiddleware)
    app.include_router(requests_router.router, prefix="/v1")
    app.include_router(status_router.router, prefix="/v1")
    keys = {"owner": a_key, "other": b_key, "admin": admin}

    def ask(who, method="PATCH", request_id="r", **body):
        async def main():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("203.0.113.5", 1)),
                base_url="http://engine.test",
                headers={"Authorization": f"Bearer {keys[who]}"},
            ) as client:
                if method == "GET":
                    return await client.get(body.get("path", "/v1/requests"))
                return await client.patch(f"/v1/requests/{request_id}", json=body)

        return asyncio.run(main())

    yield SimpleNamespace(ask=ask, state={"actor": f"key:{a.id}"})
    key_store._store = None
    settings.clear_overrides()


@pytest.fixture(params=["text", "picture", "generation"])
def live(request, world):
    """A live request of each kind the list shows; its class object."""
    if request.param == "text":
        info = x_yunshu.RequestInfo("r", "POST", "/v1/chat/completions")
        info.scope_state = world.state
        x_yunshu.registry.add(info)
        yield info.work
        x_yunshu.registry.remove(info)
    elif request.param == "picture":
        call = modality_metrics.Call("r", "image", "/v1/images/generations", scope_state=world.state)  # fmt: skip
        modality_metrics.ledger.begin(call)
        yield call.work
        modality_metrics.ledger.end(call)
    else:
        gen = get_request_tracker().register("r", "m", owner=world.state["actor"])
        yield gen.cancel_event.work
        get_request_tracker().unregister("r")


def test_its_owner_and_the_admin_change_it_and_nobody_else(world, live, presence):
    assert world.ask("other", **{"class": "background"}).status_code == 404
    assert not live.background
    r = world.ask("owner", **{"class": "background"})
    assert r.status_code == 200 and r.json()["class"] == "background"
    assert live.background and live.reason == "user"
    with presence.enter():
        live.waits = True  # what paused work says of itself
        (row,) = world.ask("owner", "GET").json()["data"]
        assert (row["class"], row["queue_reason"]) == ("background", "background")
    assert world.ask("other", "GET").json()["data"] == []
    assert world.ask("owner", **{"class": "interactive"}).status_code == 200
    assert not live.background
    assert world.ask("admin", **{"class": "background"}).status_code == 200
    assert live.background and live.reason == "admin"
    assert world.ask("owner", **{"class": "interactive"}).status_code == 403
    assert live.background, "what the admin asked is not its client's to lift"


def test_what_a_key_made_background_only_an_admin_lifts(world, live):
    live.lower("key")
    assert world.ask("owner", **{"class": "background"}).status_code == 200
    assert live.reason == "key", "saying it again must not make it the owner's to lift"
    assert world.ask("owner", **{"class": "interactive"}).status_code == 403
    assert live.background
    assert world.ask("admin", **{"class": "interactive"}).status_code == 200
    assert not live.background


def test_unknown_requests_and_values(world):
    assert (
        world.ask("owner", request_id="none", **{"class": "background"}).status_code
        == 404
    )
    assert world.ask("owner", **{"class": "first"}).status_code == 422


def test_a_request_that_stands_still_is_counted_as_waiting_and_has_no_speed(
    world, presence
):
    """It was "decoding" for the console, with the speed it had before it stopped."""
    now = x_yunshu.time.perf_counter()
    infos = []
    for name in ("r", "other"):
        info = x_yunshu.RequestInfo(name, "POST", "/v1/chat/completions")
        info.scope_state = world.state
        stats = vbr.RunStats(generated=50)
        stats.t_submit = stats.t_admit = stats.t_prefill_start = now - 6
        stats.t_first, stats.t_last = now - 5, now
        info.gen = SimpleNamespace(stats=stats, model="m", request_id=name, cancel_event=threading.Event())  # fmt: skip
        info._gen_samples = [(now - 2, 10)]
        x_yunshu.registry.add(info)
        infos.append(info)
    try:

        def look():
            r = world.ask("owner", "GET", path="/v1/yunshu/status").json()
            return r["requests"], r["throughput"]["live_decode_tps"]

        with presence.enter():
            before, tps = look()
            assert (before["decode"], before["waiting"], before["active"]) == (2, 0, 2)
            infos[0].work.lower("user")
            after, slower = look()
        assert (after["decode"], after["waiting"], after["active"]) == (1, 1, 2)
        assert 0.4 * tps < slower < 0.6 * tps
        (row,) = [i for i in after["items"] if i["request_id"] == "r"]
        assert row["queue_reason"] == "background" and "tokens_per_second" not in row
    finally:
        for info in infos:
            x_yunshu.registry.remove(info)


@pytest.mark.parametrize("kind", ["direct", "single", "unsliced", "generator"])
def test_every_aux_submission_waits_for_foreground_and_can_disconnect(presence, kind):
    """One item, disabled slicing and generator construction use the same policy as a slice."""
    from yunshu_engine.engine_work import run_engine_work

    async def main():
        work, ran, gone = WorkClass(-1), [], threading.Event()
        current_class.set(work)

        def make_gen():
            ran.append("built")
            return iter(())

        if kind == "direct":
            call = run_engine_work(
                _Engine(), lambda: ran.append("ran"), cancel_event=gone
            )
        elif kind == "generator":
            call = run_stepped(_Engine(), make_gen, slice_ms=0, cancel_event=gone)
        else:
            call = run_sliced(
                _Engine(),
                lambda xs: ran.extend(xs),
                [1] if kind == "single" else [1, 2],
                slice_ms=40 if kind == "single" else 0,
                cancel_event=gone,
            )
        with presence.enter():
            task = asyncio.create_task(call)
            await _until(lambda: work.waits)
            assert ran == []
            gone.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
            assert ran == [] and not work.waits

    asyncio.run(main())


def test_paused_generator_closes_without_waiting_for_foreground(presence):
    async def main():
        work, ran, gone = WorkClass(), [], threading.Event()
        current_class.set(work)

        def steps():
            try:
                for i in range(200):
                    ran.append(i)
                    yield
            finally:
                ran.append("closed")

        task = asyncio.create_task(
            run_stepped(_Engine(), steps, slice_ms=40, cancel_event=gone)
        )
        await _until(lambda: len(ran) > 2)
        with presence.enter():
            work.lower("user")
            await _until(lambda: work.waits)
            gone.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
            assert ran[-1] == "closed"

    asyncio.run(main())
