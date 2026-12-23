"""A WebRTC call holds its model for as long as it lasts (review H92 F3): the request that started it has been answered."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.support.gateway_registry import registry
from yunshu_engine.model_manager import ModelManager, ModelType, lease_scope
from yunshu_gateway.realtime import session as rs

REAL = rs.RealtimeSession


@pytest.fixture
def manager(monkeypatch):
    m = ModelManager(max_memory_bytes=None)
    m.register_model("chat", "/x", estimated_bytes=1, model_type=ModelType.LLM)
    entry = m._entries["chat"]
    entry.engine = SimpleNamespace(
        generate_stream=None, has_active_requests=lambda: False, is_loaded=True
    )
    entry.is_loaded = True
    monkeypatch.setattr(registry(), "model_manager", m)
    monkeypatch.setattr(registry(), "engine", None)
    return m


def _session(engine, model="chat"):
    s = REAL.__new__(REAL)
    s.registry, s.session = registry(), SimpleNamespace(model=model)
    s._initial_engine, s._initial_model = engine, model
    return s


def test_the_engine_a_session_began_with_is_held_and_never_used_after_its_unload(
    manager,
):
    entry = manager._entries["chat"]
    engine = entry.engine
    s = _session(engine)
    with lease_scope():
        assert s._resolve_engine() is engine and entry.leases == 1
    assert entry.leases == 0
    entry.engine, entry.is_loaded, engine.is_loaded = None, False, False
    assert s._resolve_engine() is None  # not the stopped one


def test_a_call_opens_its_own_scope(manager, monkeypatch):
    """The real route with a stand-in peer connection: the scope of the POST is closed before the session runs."""
    pytest.importorskip("aiortc")
    pytest.importorskip("av")
    import aiortc

    from yunshu_gateway.realtime import webrtc

    entry, seen, handlers = manager._entries["chat"], [], {}
    done = asyncio.Event()

    class Peer:
        def __init__(self, *a):
            self.connectionState, self.localDescription = "new", SimpleNamespace(sdp="")

        def on(self, name):
            return lambda fn: handlers.setdefault(name, fn)

        def addTrack(self, track):
            pass

        def __getattr__(self, name):
            async def nothing(*a):
                pass

            return nothing

    class Session:
        def __init__(self, socket, reg, dialect):
            self.session = SimpleNamespace(update=lambda c: None, model="chat")
            self._real = _session(entry.engine)

        async def run(self):
            try:
                self._real._resolve_engine()
                seen.append(entry.leases)
            finally:
                done.set()

    async def bind(*a, **k):
        await manager.get_engine("chat")
        return SimpleNamespace(apply=lambda s: None)

    monkeypatch.setattr(rs, "RealtimeSession", Session)
    from yunshu_gateway.routers import realtime as router

    monkeypatch.setattr(router, "resolve_binding", bind)

    async def main():
        request = SimpleNamespace(
            headers={"content-type": "application/sdp"},
            query_params={},
            body=lambda: _body(),
            app=SimpleNamespace(state=SimpleNamespace(registry=registry())),
        )
        with lease_scope():
            await webrtc._create_call(
                request, None, None, lambda **k: None, Peer,
                lambda **k: SimpleNamespace(**k), aiortc,
            )  # fmt: skip
            assert entry.leases == 1
            channel = SimpleNamespace(label="oai-events", on=lambda *a: None)
            handlers["datachannel"](channel)
        assert entry.leases == 0  # the POST is over
        await asyncio.wait_for(done.wait(), 5)
        await asyncio.sleep(0.05)

    async def _body():
        return b"v=0"

    try:
        asyncio.run(main())
    finally:
        webrtc._calls.clear()
    assert seen == [1]  # held by the call itself
    assert entry.leases == 0
