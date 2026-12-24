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
    cans = {}
    for name, can in (
        ("chat", "generate_stream"),
        ("chat2", "generate_stream"),
        ("ears", "transcribe"),
        ("ears2", "transcribe"),
        ("voice", "synthesize"),
        ("image", "generate"),
    ):
        kind = {"transcribe": ModelType.ASR, "synthesize": ModelType.TTS}.get(can)
        m.register_model(
            name, "/x/" + name, estimated_bytes=GB, model_type=kind or ModelType.LLM
        )
        cans[name] = can
        e = m._entries[name]
        e.is_loaded, e.engine = True, _engine(**{can: 1})
        e.lease = ledger.reserve(f"model:{name}", Kind.WEIGHTS, GB)
    loads = []

    def unload(name):
        e = m._entries[name]
        assert not e.leases, f"{name} is held"
        e.is_loaded, e.engine = False, None
        e.lease.release()
        e.lease = None

    async def create(entry, config):
        loads.append(entry.model_id)
        await asyncio.sleep(0.01)
        return _engine(**{cans[entry.model_id]: 1})

    monkeypatch.setattr(m, "_create_and_load_engine", create)
    return SimpleNamespace(
        manager=m, free=free, ledger=ledger, unload=unload, loads=loads
    )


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


def _told(s):
    return [e["x_yunshu_models"] for e in s.ws.sent if "x_yunshu_models" in e]


async def _until(true, s=2.0):
    for _ in range(int(s / 0.005)):
        if true():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("never")


def _idle_session(pool, monkeypatch, work, seconds=0.15):
    monkeypatch.setattr(rs, "MODELS_IDLE_S", seconds)
    s = _session(pool)

    async def main():
        await s._hold_models()
        watch = asyncio.create_task(s._leave_models_when_idle())
        try:
            await work(s)
        finally:
            watch.cancel()

    _in_a_session(pool, main)
    assert _held(pool) == []


def test_an_idle_session_gives_its_models_free_and_gets_them_back(pool, monkeypatch):
    """A forgotten tab kept three models for good (H97 S4)."""

    async def work(s):
        await _until(lambda: _told(s) == ["released"])
        assert _held(pool) == []
        for name in ("chat", "voice"):
            pool.unload(name)
        # an update alone does not bring them back
        await s._handle_session_update({"session": {"temperature": 0.7}})
        assert _held(pool) == [] and pool.loads == []
        await s._hold_models(goes_on=True)  # response.create
        assert sorted(pool.loads) == ["chat", "voice"]
        assert _told(s) == ["released", "loading", "ready"]
        assert _held(pool) == ["chat", "ears", "voice"]
        assert s.session.modalities == ["text", "audio"]  # its voice was away, not lost
        assert s._resolve_engine() is pool.manager._entries["chat"].engine

    _idle_session(pool, monkeypatch, work)


def test_nothing_is_loaded_again_that_stayed(pool, monkeypatch):
    async def work(s):
        await _until(lambda: _told(s) == ["released"])
        await s._hold_models(goes_on=True)
        assert pool.loads == [] and _told(s) == ["released"]
        assert _held(pool) == ["chat", "ears", "voice"]

    _idle_session(pool, monkeypatch, work)


@pytest.mark.parametrize("what", ["reply", "transcript", "long reply"])
def test_a_session_in_use_keeps_them_without_a_limit(pool, monkeypatch, what):
    async def work(s):
        if what == "long reply":
            s._active_response = asyncio.create_task(asyncio.sleep(0.5))
        for _ in range(10):
            await asyncio.sleep(0.05)
            if what == "reply":
                await s._observe({"type": "response.done", "response": {}})
            elif what == "transcript":
                await s._observe(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "transcript": "hello",
                    }
                )
            assert _held(pool) == ["chat", "ears", "voice"]

    _idle_session(pool, monkeypatch, work)


def test_an_open_microphone_is_no_use(pool, monkeypatch):
    """What it hears is asked of the transcriber alone, and silence keeps nothing."""

    async def work(s):
        for _ in range(8):
            await asyncio.sleep(0.05)
            await s._observe({"type": "input_audio_buffer.speech_started"})
            await s._observe(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": " ",
                }
            )
        assert _told(s) == ["released"]
        for name in ("chat", "ears", "voice"):
            pool.unload(name)
        heard = []

        async def transcribe(path):
            heard.append(path)
            return {"text": ""}

        async def create(entry, config):
            pool.loads.append(entry.model_id)
            return SimpleNamespace(
                has_active_requests=lambda: False, transcribe=transcribe
            )

        monkeypatch.setattr(pool.manager, "_create_and_load_engine", create)
        await s._transcribe_committed(b"\0\0" * 2400, "item", None)
        assert pool.loads == ["ears"] and len(heard) == 1
        await _until(lambda: _held(pool) == [])

    _idle_session(pool, monkeypatch, work)


def test_a_model_that_does_not_come_back_is_told(pool, monkeypatch):
    from yunshu_engine.memory_admission import MemoryBusyError

    async def work(s):
        await _until(lambda: _told(s) == ["released"])
        pool.unload("voice")

        async def full(entry, config):
            raise MemoryBusyError("'rival' holds the memory", 5)

        monkeypatch.setattr(pool.manager, "_create_and_load_engine", full)
        await s._hold_models(goes_on=True)
        assert [e["code"] for e in _errors(s)] == ["session_model_unavailable"]
        assert "'rival' holds the memory" in _errors(s)[0]["message"]
        assert _held(pool) == ["chat", "ears"]

    _idle_session(pool, monkeypatch, work)


def test_a_peer_that_is_gone_ends_its_call(monkeypatch):
    """Two real WebRTC peers on this Mac; one vanishes without a word. No limit of an hour is needed for it."""
    pytest.importorskip("aiortc")
    pytest.importorskip("av")
    import aioice.ice
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
    from av import AudioResampler

    from yunshu_gateway.realtime import webrtc

    assert aioice.ice.CONSENT_FAILURES * aioice.ice.CONSENT_INTERVAL * 1.2 <= 60
    monkeypatch.setattr(aioice.ice, "CONSENT_INTERVAL", 0.05)
    held = asyncio.Event()

    class Session:
        def __init__(self, socket, registry, dialect):
            self.session, self.socket = SimpleNamespace(update=lambda c: None), socket

        async def run(self):
            held.set()
            await asyncio.sleep(60)

    monkeypatch.setattr(rs, "RealtimeSession", Session)
    from yunshu_gateway.routers import realtime as router

    async def bind(*a, **k):
        return SimpleNamespace(apply=lambda s: None)

    monkeypatch.setattr(router, "resolve_binding", bind)

    async def main():
        client = RTCPeerConnection()
        client.createDataChannel("oai-events")
        client.addTransceiver("audio", direction="recvonly")
        await client.setLocalDescription(await client.createOffer())

        async def body():
            return client.localDescription.sdp.encode()

        request = SimpleNamespace(
            headers={"content-type": "application/sdp"},
            query_params={},
            body=body,
            app=SimpleNamespace(state=SimpleNamespace(registry=None)),
        )
        answer = await webrtc._create_call(
            request, None, None, RTCConfiguration, RTCPeerConnection,
            RTCSessionDescription, AudioResampler,
        )  # fmt: skip
        await client.setRemoteDescription(
            RTCSessionDescription(sdp=answer.body.decode(), type="answer")
        )
        await asyncio.wait_for(held.wait(), 20)
        assert len(webrtc._calls) == 1
        # the network is gone: no goodbye, no answers
        for t in {x.receiver.transport.transport for x in client.getTransceivers()}:
            for protocol in t._connection._protocols:
                protocol.transport.abort()
        await _until(lambda: not webrtc._calls, 10)
        await client.close()

    asyncio.run(main())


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
