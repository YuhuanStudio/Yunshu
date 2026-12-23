"""Realtime audit fixes (third-party read-only audit, rows R1-R7, R11-R16, R18): each test fails on the code before the fix."""

from __future__ import annotations

import asyncio
import json
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.websockets import WebSocketDisconnect

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime import client_secrets as rs
from yunshu_gateway.realtime import session as rt
from yunshu_gateway.realtime import session_config, wire_ga
from yunshu_gateway.realtime.webrtc import ChannelSocket, _AudioMessage
from yunshu_gateway.routers import realtime as rt_router


def _loud(ms: int, level: int = 16000) -> bytes:
    n = 24 * ms
    return struct.pack(f"<{n}h", *([level] * n))


def _session(**td):
    ws = MagicMock()
    ws.send_json = AsyncMock()
    s = rt.RealtimeSession(ws, registry())
    sent: list[dict] = []

    async def send_event(ev):
        sent.append(ev)

    s.send_event = send_event
    if td:
        s.session.turn_detection = {"type": "server_vad", "threshold": 0.5, **td}
    return s, sent


# R4: the allow-list is explicit, methods and internals cannot be overwritten
def test_session_update_cannot_overwrite_methods_or_internals():
    cfg = session_config.SessionConfig()
    original_id = cfg.id
    changed = cfg.update(
        {
            "update": "x",
            "to_dict": 1,
            "id": "evil",
            "_explicit_sampling": "a",
            "SUPPORTED_AUDIO_FORMATS": 3,
        }
    )
    assert changed == []
    assert cfg.id == original_id and callable(cfg.update) and callable(cfg.to_dict)
    assert cfg.to_dict()["id"] == original_id


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tools", "x"),
        ("tools", [1]),
        ("instructions", 5),
        ("model", ["a"]),
        ("temperature", "hot"),
        ("seed", "1"),
    ],
)
def test_session_update_refuses_wrong_types(field, value):
    cfg = session_config.SessionConfig()
    before = getattr(cfg, field)
    assert cfg.update({field: value}) == []
    assert getattr(cfg, field) == before and cfg.last_errors[0][0] == field


# R3: non-numeric turn_detection fields are refused, VAD keeps working
@pytest.mark.parametrize(
    "bad",
    [
        {"threshold": "high"},
        {"threshold": 2},
        {"prefix_padding_ms": "300"},
        {"silence_duration_ms": None},
        {"barge_in_min_ms": [1]},
        {"create_response": "no"},
    ],
)
@pytest.mark.asyncio
async def test_bad_turn_detection_never_reaches_the_vad(bad):
    s, sent = _session()
    before = dict(s.session.turn_detection)
    assert "turn_detection" not in s.session.update(
        {"turn_detection": {"type": "server_vad", **bad}}
    )
    assert s.session.turn_detection == before
    chunk = _loud(50)
    s._audio_buffer.extend(chunk)
    await s._run_vad(chunk)  # raised TypeError before
    s._trim_idle_audio(s.session.turn_detection)


# R2: create_response / interrupt_response survive the GA mapping and are honoured
def test_ga_turn_detection_flags_are_kept_and_echoed():
    cfg = session_config.SessionConfig()
    ev = wire_ga.from_ga(
        {
            "type": "session.update",
            "session": {
                "audio": {
                    "input": {
                        "turn_detection": {
                            "type": "server_vad",
                            "create_response": False,
                            "interrupt_response": False,
                        }
                    }
                }
            },
        }
    )
    cfg.update(ev["session"])
    assert cfg.turn_detection["create_response"] is False
    ga = wire_ga.to_ga({"type": "session.updated", "session": cfg.to_dict()})[0]
    td = ga["session"]["audio"]["input"]["turn_detection"]
    assert td["create_response"] is False and td["interrupt_response"] is False


@pytest.mark.asyncio
async def test_create_response_false_commits_without_responding():
    s, _ = _session(create_response=False, silence_duration_ms=100)
    s._auto_commit_and_respond = AsyncMock()
    for _ in range(2):
        chunk = _loud(50)
        s._audio_buffer.extend(chunk)
        await s._run_vad(chunk)
    for _ in range(3):
        chunk = bytes(2400 * 2)  # 100 ms of silence
        s._audio_buffer.extend(chunk)
        await s._run_vad(chunk)
    await s._lane
    assert s._auto_commit_and_respond.await_args.kwargs["respond"] is False


@pytest.mark.asyncio
async def test_interrupt_response_false_never_cancels_the_reply():
    s, _ = _session(interrupt_response=False, barge_in_min_ms=50)
    resp = MagicMock()
    resp.done.return_value = False
    s._active_response = resp
    s._handle_response_cancel = AsyncMock()
    for _ in range(4):
        chunk = _loud(50)
        s._audio_buffer.extend(chunk)
        await s._run_vad(chunk)
    s._handle_response_cancel.assert_not_called()


# R5: malformed frames do not end the session
@pytest.mark.asyncio
async def test_malformed_and_binary_frames_get_an_error_and_the_session_lives():
    ws = MagicMock()
    ws.send_json = AsyncMock()
    ws.close = AsyncMock()
    frames = [
        "[]",
        "null",
        "123",
        KeyError("text"),
        '{"type":"session.update","session":{"voice":"alloy"}}',
        WebSocketDisconnect(),
    ]

    async def receive():
        f = frames.pop(0)
        if isinstance(f, BaseException):
            raise f
        return f

    ws.receive_text = receive
    s = rt.RealtimeSession(ws, registry())
    await s.run()
    types = [c.args[0]["type"] for c in ws.send_json.await_args_list]
    assert types.count("error") >= 4  # one per bad frame
    assert "session.updated" in types  # the frame after them was still served


@pytest.mark.asyncio
async def test_a_crashing_handler_does_not_end_the_session():
    ws = MagicMock()
    ws.send_json = AsyncMock()
    ws.close = AsyncMock()
    frames = [
        '{"type":"boom"}',
        '{"type":"session.update","session":{}}',
        WebSocketDisconnect(),
    ]

    async def receive():
        f = frames.pop(0)
        if isinstance(f, BaseException):
            raise f
        return f

    ws.receive_text = receive
    s = rt.RealtimeSession(ws, registry())
    s._handle_event = AsyncMock(side_effect=[RuntimeError("x"), None])
    await s.run()
    assert s._handle_event.await_count == 2


# R6: a config object named audio must not make control events droppable
def test_webrtc_feed_keeps_session_update_with_audio_config_a_control_event():
    sock = ChannelSocket(MagicMock(), None)
    sock.feed(
        json.dumps(
            {"type": "session.update", "session": {"audio": {"output": {"voice": "x"}}}}
        )
    )
    assert not isinstance(sock.incoming.get_nowait(), _AudioMessage)
    sock.feed(
        json.dumps(
            {
                "type": "input_audio_buffer.append",
                "audio": "AA==",
                "session": {"audio": {"input": {}}},
            }
        )
    )
    assert isinstance(sock.incoming.get_nowait(), _AudioMessage)


# R1 / R7 / R18: the WebRTC call resolves key, model and kind like the WebSocket
@pytest.mark.asyncio
async def test_binding_carries_key_model_and_kind(monkeypatch):
    engine = SimpleNamespace(is_loaded=True)

    monkeypatch.setattr(registry(), "engine", None)
    monkeypatch.setattr(
        registry(), "get_engine_for_model", AsyncMock(return_value=engine)
    )
    principal = SimpleNamespace(key_id="key_1")
    b = await rt_router.resolve_binding(
        registry(),
        principal=principal,
        secret=None,
        model="gpt-realtime",
        intent="transcription",
    )
    s, _ = _session()
    b.apply(s)
    assert s._key_id == "key_1" and s._secret_kind == "transcription"
    assert s._initial_engine is engine and s.session.model == "gpt-realtime"

    sec = rs.mint(
        {"model": "alias-model", "voice": "alloy"}, "realtime", 60, key_id="key_2"
    )
    b2 = await rt_router.resolve_binding(
        registry(), principal=None, secret=sec, model=None, intent=None
    )
    s2, _ = _session()
    b2.apply(s2)
    assert (
        s2._key_id == "key_2"
        and s2.session.model == "alias-model"
        and s2.session.id == sec.session_id
    )


@pytest.mark.asyncio
async def test_binding_unknown_model_is_a_404(monkeypatch):

    monkeypatch.setattr(registry(), "engine", None)
    monkeypatch.setattr(
        registry(), "get_engine_for_model", AsyncMock(side_effect=KeyError("m"))
    )
    with pytest.raises(rt_router.SessionBindError) as exc:
        await rt_router.resolve_binding(
            registry(), principal=None, secret=None, model="nope", intent=None
        )
    assert exc.value.status == 404 and exc.value.error["code"] == "model_not_found"


# R13: the session type is fixed once set; a refused update does not flip it
@pytest.mark.asyncio
async def test_a_refused_update_does_not_flip_the_type_and_transcription_is_immutable():
    s, sent = _session()
    await s._handle_event(
        {"type": "session.update", "session": {"type": "transcription", "tools": "x"}}
    )
    assert s._secret_kind != "transcription"
    await s._handle_event(
        {"type": "session.update", "session": {"type": "transcription"}}
    )
    assert s._secret_kind == "transcription"
    sent.clear()
    await s._handle_event({"type": "session.update", "session": {"type": "realtime"}})
    assert sent[-1]["error"]["code"] == "session_type_immutable"
    assert s._secret_kind == "transcription"


# R12: item ids and shapes, truncate and delete rules
@pytest.mark.asyncio
async def test_item_create_truncate_delete_validation():
    s, sent = _session()
    await s._handle_conversation_item_create({"item": "x"})
    assert sent[-1]["error"]["code"] == "missing_required_parameter"
    await s._handle_conversation_item_create(
        {"item": {"id": None, "type": "message", "role": "user", "content": []}}
    )
    await s._handle_conversation_item_create(
        {"item": {"id": None, "type": "message", "role": "user", "content": []}}
    )
    assert not any(
        "already exists" in e.get("error", {}).get("message", "") for e in sent
    )
    assert len({it.item_id for it in s.conversation.items}) == 2
    uid = s.conversation.items[0].item_id
    await s._handle_conversation_item_truncate({"item_id": uid, "audio_end_ms": 5})
    assert "assistant" in sent[-1]["error"]["message"]
    await s._handle_conversation_item_create(
        {
            "item": {
                "id": "a1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "audio"}],
            }
        }
    )
    await s._handle_conversation_item_truncate({"item_id": "a1", "audio_end_ms": -1})
    assert sent[-1]["type"] == "error"
    resp = MagicMock()
    resp.done.return_value = False
    resp._item_id = "a1"
    s._active_response = resp
    await s._handle_conversation_item_delete({"item_id": "a1"})
    assert sent[-1]["type"] == "error" and s.conversation.has_item("a1")


# R11: the overflow path drops the pending utterance state with the audio
@pytest.mark.asyncio
async def test_buffer_overflow_clears_the_pending_utterance(monkeypatch):
    s, _ = _session()
    monkeypatch.setattr(session_config, "_max_input_audio_bytes", lambda: 100)
    s._pending_user_item_id = "item_old"
    s._vad_speech_start_offset = 50
    s._barge_in_fired = True
    import base64

    await s._handle_input_audio_buffer_append(
        {"audio": base64.b64encode(bytes(400)).decode()}
    )
    assert (
        s._pending_user_item_id is None
        and s._vad_speech_start_offset == 0
        and not s._barge_in_fired
    )


# R15: one key cannot evict other keys' secrets
def test_a_key_evicts_only_its_own_secrets():
    rs.reset()
    victim = rs.mint({}, "realtime", 30, key_id="victim")
    for _ in range(rs.MAX_LIVE_PER_KEY + 20):
        rs.mint({}, "realtime", 7200, key_id="attacker")
    assert rs.lookup(victim.value) is victim
    assert (
        sum(1 for v in rs._secrets.values() if v.key_id == "attacker")
        <= rs.MAX_LIVE_PER_KEY
    )
    rs.reset()


# R16: response.cancel names a response
@pytest.mark.asyncio
async def test_response_cancel_with_a_response_id_cancels_only_that_response():
    from yunshu_gateway.ws_transport import Connection

    conn = Connection.__new__(Connection)
    conn.dialect = "responses"
    conn.jobs = {}
    conn._error = AsyncMock()

    def job(jid, rid):
        return SimpleNamespace(
            id=jid, stream_id=None, response_id=rid, reason=None, task=MagicMock()
        )

    a, b = job("a", "resp_1"), job("b", "resp_2")
    conn.jobs = {"a": a, "b": b}
    await conn._cancel(
        {"type": "response.cancel", "response_id": "resp_2"}, "cancelled"
    )
    b.task.cancel.assert_called_once()
    a.task.cancel.assert_not_called()
    await conn._cancel(
        {"type": "response.cancel", "response_id": "resp_nope"}, "cancelled"
    )
    conn._error.assert_awaited()
    assert asyncio.iscoroutinefunction(conn._cancel)


# R10: speech_started / speech_stopped milliseconds are on the session's audio timeline, not the trimmed buffer
@pytest.mark.asyncio
async def test_vad_timestamps_follow_the_session_audio_timeline():
    import base64

    s, sent = _session(prefix_padding_ms=100, silence_duration_ms=200)
    s._auto_commit_and_respond = AsyncMock()

    async def feed(pcm: bytes):
        await s._handle_input_audio_buffer_append(
            {"audio": base64.b64encode(pcm).decode()}
        )

    for _ in range(30):  # 3 s of idle silence, trimmed as it arrives
        await feed(bytes(2400 * 2))
    await feed(_loud(100))  # speech: 3000 .. 3100 ms of the stream
    for _ in range(3):
        await feed(bytes(2400 * 2))
    await s._lane
    started = [e for e in sent if e["type"] == "input_audio_buffer.speech_started"]
    stopped = [e for e in sent if e["type"] == "input_audio_buffer.speech_stopped"]
    assert started and started[0]["audio_start_ms"] == 3000
    assert stopped and stopped[0]["audio_end_ms"] == 3100


# R9: an auto-response whose ASR finished while another response runs waits for it instead of erroring
@pytest.mark.asyncio
async def test_auto_response_queues_behind_a_response_started_during_the_asr():
    s, sent = _session()
    release = asyncio.Event()

    async def other():
        await release.wait()

    s._active_response = asyncio.create_task(other())
    s._handle_input_audio_buffer_commit = AsyncMock(return_value=True)
    order: list[str] = []

    async def create(event):
        order.append("create")
        assert s._active_response is None or s._active_response.done()

    s._handle_response_create = create
    task = asyncio.create_task(s._auto_commit_and_respond(("pcm", "item_x")))
    await asyncio.sleep(0.05)
    assert order == [] and not task.done()  # waiting, no error event
    release.set()
    await task
    assert order == ["create"]
    assert not [e for e in sent if e["type"] == "error"]


# R17: the Responses / stream WebSocket takes the browser key subprotocol and echoes an accepted one
def test_stream_ws_credential_from_the_key_subprotocol_and_accept_echo():
    from yunshu_gateway import auth_guard

    ws = SimpleNamespace(
        headers={},
        scope={"subprotocols": ["realtime", "openai-insecure-api-key.sk-abc"]},
        query_params={},
    )
    assert auth_guard.ws_credential(ws) == "sk-abc"
    assert auth_guard.ws_accept_subprotocol(ws) == "realtime"
    assert auth_guard.ws_accept_subprotocol(ws, "realtime") == "realtime"
    only_key = SimpleNamespace(
        headers={"x-api-key": "k"},
        scope={"subprotocols": ["openai-insecure-api-key.z"]},
        query_params={},
    )
    assert auth_guard.ws_accept_subprotocol(only_key) is None
    assert auth_guard.ws_credential(only_key) == "z"


# R8: a response.cancel behind audio that is being processed is not held up by that processing
@pytest.mark.asyncio
async def test_cancel_is_not_queued_behind_slow_audio_processing():
    from starlette.websockets import WebSocketDisconnect as Disc

    ws = MagicMock()
    ws.send_json = AsyncMock()
    gate = asyncio.Event()
    frames = [
        json.dumps({"type": "input_audio_buffer.append", "audio": ""}),
        json.dumps({"type": "response.cancel"}),
    ]

    async def receive_text():
        if frames:
            return frames.pop(0)
        await gate.wait()
        raise Disc()

    ws.receive_text = receive_text
    s = rt.RealtimeSession(ws, registry())
    order: list[str] = []
    slow = asyncio.Event()

    async def handle(event):
        kind = event["type"]
        if kind == "input_audio_buffer.append":
            await slow.wait()  # the Silero / MLX wait
        order.append(kind)
        if kind == "response.cancel":
            slow.set()
            gate.set()

    s._handle_event = handle
    s.send_event = AsyncMock()
    await asyncio.wait_for(s.run(), 5)
    assert order == ["response.cancel", "input_audio_buffer.append"]


# ... and keeps its place behind a response.create
@pytest.mark.asyncio
async def test_cancel_keeps_its_order_behind_a_non_audio_event():
    from starlette.websockets import WebSocketDisconnect as Disc

    ws = MagicMock()
    ws.send_json = AsyncMock()
    frames = [
        json.dumps({"type": "response.create"}),
        json.dumps({"type": "response.cancel"}),
    ]

    async def receive_text():
        if frames:
            return frames.pop(0)
        await asyncio.sleep(0.05)
        raise Disc()

    ws.receive_text = receive_text
    s = rt.RealtimeSession(ws, registry())
    order: list[str] = []

    async def handle(event):
        await asyncio.sleep(0.01)
        order.append(event["type"])

    s._handle_event = handle
    s.send_event = AsyncMock()
    await asyncio.wait_for(s.run(), 5)
    assert order == ["response.create", "response.cancel"]


@pytest.mark.asyncio
async def test_unknown_session_field_reports_error_and_applies_known_fields():
    s, sent = _session()
    await s._handle_event(
        {
            "type": "session.update",
            "session": {"instructions": "hello", "unknown_setting": 1},
        }
    )
    error = next(event["error"] for event in sent if event["type"] == "error")
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "session.unknown_setting"
    assert s.session.instructions == "hello"
    assert any(event["type"] == "session.updated" for event in sent)


def test_fields_of_the_reference_session_give_no_error():
    from yunshu_gateway.realtime.session_config import SessionConfig

    config = SessionConfig()
    config.update({"id": "sess_1", "tracing": None, "include": [], "temprature": 1})
    assert [field for field, _ in config.last_errors] == ["temprature"]
