"""Idle code-execution processes are closed by themselves, not only when the next code call arrives."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from yunshu_gateway.sandbox import repl


class _Session:
    def __init__(self, executor, container):
        self.c, self.paused, self._active = container, False, False
        self.last_used, self.killed = 0.0, False

    def kill(self):
        self.killed = True


@pytest.mark.asyncio
async def test_an_idle_process_is_closed_without_another_call(monkeypatch):
    monkeypatch.setattr(repl, "ReplSession", _Session)
    monkeypatch.setattr(repl, "IDLE_TTL", 0.05)
    monkeypatch.setattr(repl, "REAP_SECONDS", 0.02)
    pool = repl.ReplPool()
    idle = pool.get(None, SimpleNamespace(id="a"))
    busy = pool.get(None, SimpleNamespace(id="b"))
    busy._active = True
    await asyncio.sleep(0.2)
    assert idle.killed and not busy.killed
    assert set(pool.sessions) == {"b"}
    busy._active = False
    await asyncio.sleep(0.2)
    assert busy.killed and not pool.sessions
