"""A voice session holds the models it uses, all of them, for as long as it uses them (review H97 R2, R3)."""

from __future__ import annotations

import asyncio
import contextvars
from types import SimpleNamespace

import pytest

from yunshu_engine.memory_admission import HostMemory
from yunshu_engine.memory_ledger import Kind, MemoryLedger
from yunshu_engine.model_manager import ModelManager, ModelType, lease_scope
from yunshu_gateway.realtime import session as rs

GB = 1 << 30


def _engine(**can):
    return SimpleNamespace(
        has_active_requests=lambda: False, is_loaded=True, **dict.fromkeys(can, print)
    )


@pytest.fixture
def pool(monkeypatch):
    free = {"host": 30 * GB}
    ledger = MemoryLedger(
        read=lambda: HostMemory(64 * GB, free["host"], 0, 1),
        working_set=lambda: None,
        active_bytes=lambda: 0,
        submit=lambda fn: fn(),
    )
    monkeypatch.setattr(ledger, "ceiling_free", lambda: None)
    monkeypatch.setattr(ledger, "reclaimable_bytes", lambda: 0)
    monkeypatch.setattr("yunshu_engine.model_manager.get_ledger", lambda: ledger)
    m = ModelManager(max_memory_bytes=None, kv_reserve_ratio=0.0)
    ledger.other_models = m._other_models
    for name, can in (
        ("chat", "generate_stream"),
        ("chat2", "generate_stream"),
        ("ears", "transcribe"),
        ("ears2", "transcribe"),
        ("voice", "synthesize"),
        ("image", "generate"),
    ):
        m.register_model(
            name, "/x/" + name, estimated_bytes=GB, model_type=ModelType.LLM
        )
        e = m._entries[name]
        e.is_loaded, e.engine = True, _engine(**{can: 1})
        e.lease = ledger.reserve(f"model:{name}", Kind.WEIGHTS, GB)
    return SimpleNamespace(manager=m, free=free, ledger=ledger)


class Socket:
    def __init__(self):
        self.sent = []

    async def send_json(self, event):
        self.sent.append(event)


def _session(pool, model="chat"):
    registry = SimpleNamespace(
        model_manager=pool.manager, engine=None, get_engine=lambda: None
    )
    s = rs.RealtimeSession(Socket(), registry)
    s.session.model = model
    s.session.modalities = ["text", "audio"]
    return s


def _held(pool):
    return sorted(e.model_id for e in pool.manager._loaded() if e.leases)


def _errors(s):
    return [e["error"] for e in s.ws.sent if e.get("type") == "error"]


def _in_a_session(pool, work):
    async def main():
        with lease_scope():
            return await work()

    return asyncio.run(main())


def test_chat_ears_and_voice_are_held_to_the_end(pool):
    s = _session(pool)

    async def work():
        await s._hold_models()
        assert _held(pool) == ["chat", "ears", "voice"]
        # anybody else's request may take only what is left
        order = contextvars.Context().run(pool.manager._eviction_order)
        assert sorted(e.model_id for e in order) == ["chat2", "ears2", "image"]
        # and the session's own reply does not count on them
        assert "voice" not in pool.manager._other_models(None)[2]

    _in_a_session(pool, work)
    assert _held(pool) == [] and _errors(s) == []


def test_an_update_moves_the_hold(pool):
    s = _session(pool)

    async def work():
        await s._hold_models()
        await s._handle_session_update(
            {
                "session": {
                    "model": "chat2",
                    "input_audio_transcription": {"model": "ears2"},
                }
            }
        )
        assert _held(pool) == ["chat2", "ears2", "voice"]
        await s._handle_session_update({"session": {"modalities": ["text"]}})
        assert _held(pool) == ["chat2", "ears2"]

    _in_a_session(pool, work)
    assert _held(pool) == []


def test_a_running_reply_keeps_the_model_it_began_with(pool):
    s = _session(pool)

    async def work():
        await s._hold_models()
        s._active_response = asyncio.create_task(asyncio.sleep(5))
        await s._handle_session_update({"session": {"model": "chat2"}})
        assert "chat" in _held(pool)
        s._active_response.cancel()
        await asyncio.sleep(0)
        await s._hold_models()  # the next reply asks again
        assert _held(pool) == ["chat2", "ears", "voice"]

    _in_a_session(pool, work)


def test_models_that_leave_no_room_for_a_reply_are_told_at_once(pool):
    """Not after 120 s of silence. What others hold does not count: it goes."""
    s = _session(pool)
    pool.free["host"] = 0

    async def work():
        await s._hold_models()
        assert _errors(s) == []  # three other models could go
        for name in ("chat2", "ears2", "image"):
            pool.manager._entries[name].is_pinned = True
        await s._hold_models()
        await s._hold_models()  # once for one set of models
        assert [e["code"] for e in _errors(s)] == ["session_models_do_not_fit"]
        assert "chat, ears, voice" in _errors(s)[0]["message"]
        assert "1.5 GiB" in _errors(s)[0]["message"]
        for name in ("ears", "voice"):
            pool.manager._entries[name].is_pinned = True
        await s._handle_session_update({"session": {"modalities": ["text"]}})
        assert len(_errors(s)) == 2  # another set, still too much
        pool.free["host"] = 4 * GB
        await s._handle_session_update({"session": {"modalities": ["text"]}})
        assert len(_errors(s)) == 2

    _in_a_session(pool, work)


def test_a_background_response_holds_its_model_between_two_rounds(monkeypatch):
    """The scope of the request that started it is closed when the queued answer leaves (H97 R5)."""
    from yunshu_engine.serving.lease_scope import lease_scope_now
    from yunshu_gateway import stored_responses
    from yunshu_gateway.routers import responses as r

    seen, store = [], {}
    monkeypatch.setattr(stored_responses, "store_response", store.__setitem__)
    monkeypatch.setattr(stored_responses, "get_stored_response", store.get)

    async def create(req, request):
        scope = lease_scope_now()
        seen.append(scope is not None and not scope.closed)
        rid = next(iter(store))
        store[rid] = {**store[rid], "status": "completed"}

    monkeypatch.setattr(r, "create_response", create)
    monkeypatch.setattr(r, "DetachedRequest", lambda request: request)
    from yunshu_gateway.wire.parsers.responses import ResponsesRequest

    async def main():
        request = SimpleNamespace(
            state=SimpleNamespace(), headers={}, scope={}, app=None, client=None
        )
        with lease_scope() as mine:
            await r._start_background_response(
                ResponsesRequest(model="chat", input="hi", background=True), request
            )
        assert mine.closed
        await asyncio.gather(*list(r._bg_tasks))

    asyncio.run(main())
    assert seen == [True]
