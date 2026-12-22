"""Cancelled sessions keep their process, so they keep their slot."""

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
