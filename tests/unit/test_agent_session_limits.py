"""Cancelled sessions keep their process, so they keep their slot; slow event readers are cut off and
resume from the log instead of queueing without bound."""

import asyncio

import pytest

from yunshu_console.agent import events, manager
from yunshu_console.agent.harness import HarnessError


class Process:
    def __init__(self):
        self.closed = False

    async def start(self):
        pass

    async def send(self, text):
        pass

    async def cancel(self):
        pass

    async def close(self):
        self.closed = True


class Adapter:
    def __init__(self):
        self.made: list[Process] = []

    def create(self, spec, emit):
        self.made.append(Process())
        return self.made[-1]


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_AGENT_ROOTS", str(tmp_path))
    adapter = Adapter()
    mgr = manager.AgentManager({"fake": adapter})

    def new():
        return mgr.create(
            {
                "harness": "fake",
                "project": str(tmp_path),
                "model": "m",
                "engine_url": "http://127.0.0.1:8000",
            }
        )

    return mgr, adapter, new


def _running(adapter):
    return sum(not p.closed for p in adapter.made)


async def test_cancelling_does_not_free_a_process_slot(agent):
    mgr, adapter, new = agent
    for _ in range(manager.MAX_SESSIONS):
        await mgr.cancel(await new())
    with pytest.raises(HarnessError):
        await new()
    assert _running(adapter) == manager.MAX_SESSIONS
    s = next(iter(mgr.sessions.values()))
    await mgr.send(s, "go on")  # a cancelled turn leaves the session usable
    await mgr.close(s)
    await new()
    assert _running(adapter) == manager.MAX_SESSIONS


async def test_failed_sessions_are_reaped_and_bounded(agent):
    mgr, adapter, new = agent
    for _ in range(manager.MAX_SESSIONS * 3):
        (await new()).emit(events.status("error"))
    assert _running(adapter) <= 1
    assert len(mgr.sessions) <= manager.MAX_SESSIONS + 1


async def test_a_slow_reader_is_cut_off_and_resumes_from_the_log(agent):
    mgr, _adapter, new = agent
    session = await new()
    _backlog, q = session.subscribe(0)
    seen = session.log[-1]["seq"]
    for i in range(manager.MAX_QUEUED * 3):
        session.emit(events.event("delta", text=str(i)))
    assert q.qsize() <= manager.MAX_QUEUED
    assert q not in session.subscribers
    last = None
    while not q.empty():
        last = q.get_nowait()
    assert last is None  # the stream ends, so the client reconnects
    backlog, _ = session.subscribe(seen)
    assert len(backlog) == manager.MAX_QUEUED * 3


async def test_watchers_of_one_session_are_capped(agent):
    _mgr, _adapter, new = agent
    session = await new()
    queues = [session.subscribe()[1] for _ in range(manager.MAX_SUBSCRIBERS * 2)]
    assert len(session.subscribers) == manager.MAX_SUBSCRIBERS
    assert queues[0].get_nowait() is None  # the oldest was ended
    assert queues[-1] in session.subscribers
    await asyncio.sleep(0)


async def test_cancelled_start_closes_the_agent_and_revokes_its_credential(
    agent, tmp_path, monkeypatch
):
    mgr, adapter, _new = agent
    entered = asyncio.Event()
    revoked = []

    async def start(self):
        entered.set()
        await asyncio.Event().wait()

    async def lend(sid):
        async def revoke():
            revoked.append(sid)

        return "session-secret", revoke

    monkeypatch.setattr(Process, "start", start)
    task = asyncio.create_task(
        mgr.create(
            {
                "harness": "fake",
                "project": str(tmp_path),
                "model": "m",
                "engine_url": "http://127.0.0.1:1",
                "home": tmp_path / "private",
            },
            lend=lend,
        )
    )
    await asyncio.wait_for(entered.wait(), 5)
    session = next(iter(mgr.sessions.values()))
    session.spec.private_home.mkdir(parents=True)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter.made[-1].closed
    assert revoked == [session.id]
    assert session.state == "closed" and not session.spec.private_home.exists()
