"""External jobs against the server: the room they get, the signals a request sends them, and the routes."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from yunshu_engine.external_jobs import ExternalJobs, Host
from yunshu_engine.memory_admission import HostAdmission, HostMemory
from yunshu_engine.memory_ledger import Kind, MemoryLedger
from yunshu_engine.serving.work_scheduler import Presence, WorkClass
from yunshu_gateway import job_leases
from yunshu_gateway.routers.yunshu import leases as routes
from yunshu_gateway.security import key_store

GB = 1 << 30


@pytest.fixture
def presence(monkeypatch):
    fresh = Presence()
    monkeypatch.setattr(job_leases, "PRESENCE", fresh)
    return fresh


@pytest.fixture
def ledger(monkeypatch):
    now = SimpleNamespace(t=1000.0, free=100 * GB)
    book = MemoryLedger(
        read=lambda: HostMemory(128 * GB, now.free, 0, 1),
        clock=lambda: now.t,
        working_set=lambda: None,
        active_bytes=lambda: 0,
        submit=lambda fn: fn(),
    )
    monkeypatch.setattr(book, "reclaimable_bytes", lambda: 0)
    monkeypatch.setattr(book, "ceiling_free", lambda: None)
    book.admission().reserve = 6 * GB
    book.now = now
    return book


@pytest.fixture
def sleeper():
    procs = []

    def start():
        p = subprocess.Popen(
            [sys.executable, "-c", "import time; print(1, flush=True); time.sleep(60)"],
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        p.stdout.readline()
        procs.append(p)
        return p

    yield start
    for p in procs:
        if p.poll() is None:
            p.kill()
        p.wait(10)


@pytest.fixture
def running(tmp_path, ledger, presence):
    """The loop's pieces without its task: each test calls ``step`` itself."""
    clock = SimpleNamespace(t=1000.0)
    jobs = ExternalJobs(tmp_path / "leases.json", clock=lambda: clock.t)
    leases = job_leases.LeaseLoop(jobs, ledger)

    async def start_and_leave():
        task = leases.start()
        task.cancel()

    asyncio.run(start_and_leave())
    leases.clock = clock
    yield leases
    leases.stop()


def test_room_leaves_the_reserve_promises_and_the_next_turn(ledger):
    assert ledger.background_room() == 94 * GB
    turn = ledger.reserve("chat", Kind.WORKSPACE, 10 * GB)
    assert ledger.background_room() == 84 * GB
    turn.release()
    ledger.note_interactive_grant(20 * GB)
    ledger.note_interactive_grant(5 * GB)
    assert ledger.background_room() == 94 * GB - int(20 * GB * 1.12)
    ledger.now.t += 1801  # the conversation is over
    assert ledger.background_room() == 94 * GB


def test_memory_a_program_holds_idle_is_not_room(monkeypatch, ledger):
    """The served model's weights are inactive pages between requests: 50 of these 75 GB are its own. Granted to a job,
    they were compressed and the next chat waited 16 s for its first token."""
    monkeypatch.setattr(
        ledger.admission(),
        "_read",
        lambda: HostMemory(128 * GB, 75 * GB, 0, 1, unclaimed=25 * GB),
    )
    ledger.admission().forget()
    assert ledger.background_room() == 19 * GB


def test_an_unreadable_host_gives_no_room(monkeypatch, ledger):
    monkeypatch.setattr(ledger.admission(), "_read", lambda: None)
    assert ledger.background_room() == 0


def test_a_jobs_promise_comes_off_the_macs_memory_not_off_our_working_set(
    running, ledger, sleeper
):
    """With 27 GiB of our own room, 60 free on the Mac and 30 promised, 27 are ours."""
    running.jobs.ask("eval", 30 * GB, sleeper().pid, gpu=False)
    running.step()
    ledger.now.free = 60 * GB
    ledger.admission()._ceiling_free = lambda: 27 * GB
    ledger.admission().forget()
    assert ledger.admission().available() == 27 * GB
    ledger.now.free = 40 * GB
    ledger.admission().forget()
    assert 9 * GB < ledger.admission().available() < 11 * GB


def test_a_request_stops_the_job_and_a_held_one_ends_it(
    running, ledger, presence, sleeper
):
    p = sleeper()
    lease = running.jobs.ask("eval", 10 * GB, p.pid, gpu=True)
    running.step()
    assert lease.state == "granted" and ledger.working()
    with presence.enter():
        running.step()
        assert lease.stopped
        assert psutil.Process(p.pid).status() == psutil.STATUS_STOPPED
        with presence.hold():
            assert presence.background_holds_memory() and not presence.take_yield()
            running.step()
            p.wait(5)
            running.step()
    assert (lease.state, lease.reason) == ("ended", "revoked")
    assert not presence.background_holds_memory() and not ledger.working()


def test_stop_continues_the_jobs_and_forgets_the_promises(
    running, ledger, presence, sleeper
):
    p = sleeper()
    running.jobs.ask("eval", 10 * GB, p.pid, gpu=True)
    running.step()
    with presence.enter():
        running.step()
    running.stop()
    assert psutil.Process(p.pid).status() != psutil.STATUS_STOPPED
    assert HostAdmission.external_promise() == 0 and not ledger.working()


def test_an_arriving_request_wakes_the_loop(tmp_path, ledger, presence, sleeper):
    from yunshu_gateway.x_yunshu import RequestInfo, registry

    jobs = ExternalJobs(tmp_path / "leases.json")
    leases = job_leases.LeaseLoop(jobs, ledger)
    p = sleeper()
    info = RequestInfo("r", "POST", "/v1/chat/completions")

    async def main():
        task = leases.start()
        try:
            lease = jobs.ask("eval", 1 * GB, p.pid, gpu=True)
            await asyncio.to_thread(leases.step)
            assert lease.state == "granted"
            with presence.enter():
                began = time.monotonic()
                registry.add(info)
                while not lease.stopped:
                    assert time.monotonic() - began < job_leases.TICK_S * 0.75
                    await asyncio.sleep(0.01)
        finally:
            registry.remove(info)
            task.cancel()
            leases.stop()

    asyncio.run(main())


# ── routes ──────────────────────────────────────────────────────────────


@pytest.fixture
def client(running, tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    key_store.configure(tmp_path / "keys.json")
    from yunshu_gateway.middleware.auth import AuthMiddleware

    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(routes.router, prefix="/v1")
    app.state.job_leases = running
    yield app
    key_store.configure(tmp_path / "none.json")


def local(app, **kw):
    return TestClient(
        app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000), **kw
    )


def test_ask_wait_and_give_back(client, running, sleeper):
    http = local(client)
    body = {"label": "eval", "bytes": 1 * GB, "pid": sleeper().pid, "gpu": True}
    made = http.post("/v1/yunshu/leases", json=body)
    assert made.status_code == 201 and made.json()["state"] == "queued"
    url = f"/v1/yunshu/leases/{made.json()['id']}"
    running.step()
    assert http.get(url).json()["state"] == "granted"
    began = time.monotonic()
    assert http.get(url, params={"wait": 0.3}).json()["state"] == "granted"
    assert time.monotonic() - began >= 0.3
    assert [x["label"] for x in http.get("/v1/yunshu/leases").json()["data"]] == [
        "eval"
    ]
    assert http.delete(url).json()["state"] == "ended"
    assert http.get("/v1/yunshu/leases/nope").status_code == 404
    assert http.post("/v1/yunshu/leases", json={**body, "pid": 1}).status_code == 422


def test_the_server_never_takes_its_own_parents(client):
    import os

    for pid in (os.getpid(), os.getppid()):
        body = {"label": "x", "bytes": 1, "pid": pid}
        assert local(client).post("/v1/yunshu/leases", json=body).status_code == 400


def test_only_this_mac_with_an_admin_key_may_ask(client):
    lan = TestClient(client, base_url="http://127.0.0.1", client=("192.168.1.9", 5000))
    assert lan.get("/v1/yunshu/leases").status_code == 403
    page = {"Origin": "http://localhost:3000"}
    body = {"label": "x", "bytes": 1, "pid": 99999}
    assert (
        local(client).post("/v1/yunshu/leases", json=body, headers=page).status_code
        == 403
    )
    store = key_store.get_store()
    _, infer = store.create("app")
    _, admin = store.create("ops", ["admin"])

    def status(secret):
        head = {"Authorization": f"Bearer {secret}"} if secret else {}
        return local(client).get("/v1/yunshu/leases", headers=head).status_code

    assert status(None) == 401  # any program on this Mac reaches the port
    assert status(infer) == 403
    assert status(admin) == 200


def test_a_change_between_two_polls_is_seen_at_once(client, running, sleeper):
    jobs, step = running.jobs, running.step
    asked = (
        local(client)
        .post(
            "/v1/yunshu/leases",
            json={"label": "job", "bytes": GB, "pid": sleeper().pid},
        )
        .json()
    )
    step()  # granted while the client was not looking
    began = time.monotonic()
    url = f"/v1/yunshu/leases/{asked['id']}"
    now = local(client).get(url, params={"wait": 20, "seen": asked["mark"]}).json()
    assert now["state"] == "granted" and time.monotonic() - began < 5
    assert now["mark"] == jobs.get(asked["id"]).mark() != asked["mark"]


def test_a_job_larger_than_the_mac_is_refused_at_once(client, sleeper):
    r = local(client).post(
        "/v1/yunshu/leases",
        json={"label": "huge", "bytes": 10_000 * GB, "pid": sleeper().pid},
    )
    assert r.status_code == 400 and "never fits" in r.json()["detail"]


def test_a_job_that_waits_an_hour_is_reported_once(running, sleeper, caplog):
    jobs = running.jobs
    p, q = sleeper(), sleeper()
    queued = jobs.ask("too big now", 500 * GB, p.pid, gpu=False)
    stopped = jobs.ask("stopped", 1 * GB, q.pid, gpu=True)
    running.step()
    jobs.tick(Host(room=lambda: 0, interactive=True, any_request=True))
    assert stopped.stopped and job_leases.long_waits(jobs) == []
    queued.asked_at -= 3700
    stopped.stopped_at -= 7300
    found = {w["id"]: w for w in job_leases.long_waits(jobs)}
    assert found[queued.id]["waited_s"] >= 3700 and "GiB" in found[queued.id]["reason"]
    assert found[stopped.id]["waited_s"] >= 7300
    for _ in range(3):
        running._report_at = -1e9
        running.report()
    assert sum("has waited" in r.message for r in caplog.records) == 2
    running.clock.t += 60
    jobs.tick(Host(room=lambda: 0, interactive=False))
    assert {w["id"] for w in job_leases.long_waits(jobs)} == {queued.id}


def test_a_background_request_without_progress_for_an_hour_is_reported(
    running, monkeypatch
):
    now = time.perf_counter()

    def info(name, priority, arrived, t_last=0.0):
        stats = SimpleNamespace(t_last=t_last, queue_detail=None)
        return SimpleNamespace(
            request_id=name, model="m", work=WorkClass(priority), arrived=arrived, stats=stats
        )  # fmt: skip

    rows = [
        info("chat", 0, now - 9000),
        info("new", -1, now - 60),
        info("queued", -1, now - 3700),
        info("paused in its reply", -1, now - 9000, now - 4000),
        info("long but running", -1, now - 9000, now - 1),
    ]
    monkeypatch.setattr(job_leases, "registry", SimpleNamespace(active=lambda: rows))
    found = {w["id"]: w["waited_s"] for w in job_leases.long_waits(running.jobs)}
    assert found == {"queued": 3700, "paused in its reply": 4000}


def test_a_paused_server_gives_the_machine_to_the_jobs(
    running, ledger, presence, sleeper
):
    """A speed window: requests are refused, and each refusal counted as one that is served. It stopped the measurement for
    30 s and marked it, and the room kept for the last conversation left no place for a big job."""
    paused = SimpleNamespace(paused=None, loaded_count=1)
    running._off = job_leases.build(paused)._off
    ledger.note_interactive_grant(40 * GB)
    job = running.jobs.ask("big", 85 * GB, sleeper().pid, gpu=True, quiet=True)
    running.step()
    assert job.state == "queued" and "GiB" in job.reason
    paused.paused = {"reason": "speed window"}
    running.step()
    assert job.state == "queued"  # a model is still being drained
    paused.loaded_count = 0
    running.step()
    assert job.state == "granted"
    with presence.enter():  # refused with 503
        running.step()
    assert not job.stopped and job.contended_at is None
    paused.paused = None
    with presence.enter():
        running.step()
    assert job.stopped


def test_the_idle_model_stays_wired_while_a_job_holds_memory_whatever_the_room(
    running, ledger, sleeper, monkeypatch
):
    said = []
    monkeypatch.setattr(ledger, "idle", lambda: SimpleNamespace(protect=said.append))
    monkeypatch.setattr(ledger, "weights_may_stay_wired", lambda: False)
    running.step()
    assert said == [False]
    job = running.jobs.ask("job", 1 * GB, sleeper().pid, gpu=False)
    running.step()
    assert job.state == "granted" and said[-1] is True
    running._loaded = lambda: False  # unloaded, or a window: every model is out
    running.step()
    assert said[-1] is False
    running._loaded = lambda: True
    running.step()
    running.jobs.release(job.id)
    running._protect()
    assert said[-2:] == [True, False]


def test_a_request_stops_the_jobs_and_measures_none(
    running, ledger, presence, sleeper, monkeypatch
):
    """Three looks at every process for each chat were 20 ms of its first token. A look has its own time."""
    from yunshu_gateway import job_leases

    lease = running.jobs.ask("eval", 10 * GB, sleeper().pid, gpu=True)
    running.step()
    assert lease.state == "granted"
    looks = []
    real = running.jobs._look
    monkeypatch.setattr(running.jobs, "_look", lambda: looks.append(1) or real())
    monkeypatch.setattr(job_leases, "TICK_S", 0.8)

    async def main():
        task = running.start()
        await asyncio.sleep(0.05)
        with presence.enter():
            for _ in range(5):
                running.wake()
                await asyncio.sleep(0.05)
            assert lease.stopped and not looks
            await asyncio.sleep(1.0)
            assert 1 <= len(looks) <= 2  # its own time, requests or not
        task.cancel()

    asyncio.run(main())
    running.stop()


def test_a_job_that_asks_does_not_wait_for_the_next_look(running, sleeper):
    """The route makes the look due; a wake for a request does not (review H121)."""

    async def main():
        task = running.start()
        await asyncio.sleep(0.05)
        running.jobs.ask("first", 1 * GB, sleeper().pid, gpu=False)
        running.look_now()
        await asyncio.sleep(0.2)
        lease = running.jobs.ask("second", 1 * GB, sleeper().pid, gpu=False)
        running.wake()
        await asyncio.sleep(0.2)
        assert lease.state == "queued"
        running.look_now()
        began = time.monotonic()
        while lease.state == "queued":
            assert time.monotonic() - began < 0.5
            await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(main())
    running.stop()


@pytest.fixture
def host(monkeypatch, ledger):
    """What the ledger reads of the Mac; 6 GiB are the reserve."""
    now = SimpleNamespace(free=60 * GB, swap=0, level=1)
    monkeypatch.setattr(
        ledger.admission(),
        "_read",
        lambda: HostMemory(128 * GB, now.free, now.swap, now.level, unclaimed=now.free),
    )

    def look(seconds: float = 2.0, **change) -> bool:
        vars(now).update(change)
        ledger.now.t += seconds
        return ledger.weights_may_stay_wired()

    return look


def test_idle_weights_stay_wired_while_the_mac_has_room(host):
    assert host()
    assert host(3600.0)  # however long nobody asks
    assert host(free=7 * GB)
    assert not host(free=5.9 * GB)  # the reserve is touched


def test_released_weights_do_not_come_back_at_once(host):
    """They count as room again: 38 changes in ten minutes in a simulation (review H122, R2)."""
    assert host()
    assert not host(free=5 * GB)
    changes = [host(free=40 * GB) for _ in range(149)]
    assert not any(changes)
    assert host(4.0)
    assert not host(free=5 * GB) and not host(299.0, free=11 * GB)
    assert not host()  # less than twice the reserve
    assert host(free=12 * GB)


@pytest.mark.parametrize(
    "bad, good",
    [({"level": 2}, {"level": 1}), ({"swap": 1 * GB}, {"swap": 1 * GB})],
)
def test_idle_weights_go_when_the_mac_is_short(host, bad, good):
    assert host()
    assert not host(**bad)
    assert host(301.0, **good)  # calm again: the old swap stays, it no longer grows


def test_a_small_mac_keeps_the_rule_it_had(host):
    """16 GB, 9 of them a model, 5 the user's programs: less than twice the reserve is free, so the idle trim decides."""
    assert not host(free=2 * GB)
    assert not host(free=7 * GB)


def test_an_unreadable_mac_keeps_the_rule_it_had(monkeypatch, ledger):
    monkeypatch.setattr(ledger.admission(), "_read", lambda: None)
    assert not ledger.weights_may_stay_wired()


def test_after_a_load_needed_the_room_the_weights_wait(host, ledger, monkeypatch):
    monkeypatch.setattr(ledger, "idle", lambda: SimpleNamespace(let_go=lambda: True))
    assert host()
    assert ledger.let_weights_go()  # not in the reading yet
    assert not host() and not host(20.0)
    assert host(10.0)


def test_the_gateways_tick_decides_without_any_job(running, host, ledger, monkeypatch):
    said = []
    monkeypatch.setattr(ledger, "idle", lambda: SimpleNamespace(protect=said.append))
    running._protect()
    running._loaded = lambda: False
    running._protect()
    running._loaded = lambda: True
    host(free=1 * GB)
    running._protect()
    assert said == [True, False, False]
