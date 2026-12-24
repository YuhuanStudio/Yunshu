"""A transcription model the session names is loaded on demand; audio that arrives meanwhile is kept."""

from __future__ import annotations

import asyncio
import base64
import json

from tests.support.gateway_registry import registry
from yunshu_engine.model_manager import ModelType
from yunshu_gateway.realtime.session import RealtimeSession


class _ASR:
    async def transcribe(self, path, **kwargs):
        import wave

        with wave.open(path, "rb") as w:
            return {"text": f"heard {w.getnframes() / w.getframerate():.1f} s"}


class _Entry:
    model_id = "asr-model"
    model_type = ModelType.ASR
    is_loaded = False
    engine = None


class _Manager:
    def __init__(self):
        self.entry = _Entry()

    def resolve_model_id(self, name):
        return "asr-model" if name in ("asr-model", "org/asr-model") else None

    def get_entry(self, name):
        return self.entry if name == "asr-model" else None

    def list_entries(self):
        return [self.entry]


class _Socket:
    def __init__(self, sent):
        self.sent = sent

    async def send_json(self, data):
        self.sent.append(data)

    async def send_text(self, data):
        self.sent.append(json.loads(data))


def _run(model: str, fail: Exception | None = None):
    reg = registry()
    reg.model_manager = manager = _Manager()
    loads: list[str] = []

    async def load(name):
        loads.append(name)
        await asyncio.sleep(0.05)
        if fail is not None:
            raise fail
        manager.entry.is_loaded, manager.entry.engine = True, _ASR()

    reg.get_engine_for_model = load
    sent: list[dict] = []

    async def go():
        session = RealtimeSession(_Socket(sent), reg)
        session._secret_kind = "transcription"
        await session._handle_session_update(
            {
                "session": {
                    "input_audio_transcription": {"model": model},
                    "turn_detection": None,
                }
            }
        )
        before = list(sent)
        audio = base64.b64encode(bytes(48000)).decode()  # 1 s, during the load
        await session._handle_input_audio_buffer_append({"audio": audio})
        await session._handle_input_audio_buffer_commit({})
        await asyncio.sleep(0.01)
        return before

    before = asyncio.run(go())
    return before, sent, loads


def _of(sent, suffix):
    return [e for e in sent if e["type"].endswith(suffix)]


def test_the_named_model_loads_and_the_early_audio_is_transcribed():
    before, sent, loads = _run("org/asr-model")
    assert loads == ["asr-model"]
    assert "Loading" in before[-1]["x_yunshu_notice"]
    assert [e["transcript"] for e in _of(sent, "transcription.completed")] == [
        "heard 1.0 s"
    ]
    assert any(
        "is loaded" in e.get("x_yunshu_notice", "")
        for e in _of(sent, "session.updated")
    )
    assert not _of(sent, "error")


def test_a_model_that_does_not_fit_says_so_and_no_other_takes_its_place():
    from yunshu_engine.exceptions import MemoryError as EngineMemoryError

    _, sent, _ = _run("asr-model", fail=EngineMemoryError("needs 5 GB, 1 free"))
    failed = _of(sent, "transcription.failed")
    assert failed and failed[0]["error"]["code"] == "insufficient_memory"
    assert not _of(sent, "transcription.completed")


def test_an_unknown_name_with_nothing_loaded_is_an_error_at_once():
    before, _, loads = _run("nope")
    assert not loads
    codes = [e["error"].get("code") for e in before if e["type"] == "error"]
    assert codes == ["model_not_found"]


def test_a_transcription_connection_is_not_told_there_is_no_chat_model():
    """The connect-time warning is for a session that will answer."""

    class _Connection(_Socket):
        async def accept(self, *args, **kwargs):
            pass

        async def close(self, *args, **kwargs):
            pass

        async def receive(self):
            return {"type": "websocket.disconnect", "code": 1000}

        async def receive_text(self):
            from fastapi import WebSocketDisconnect

            raise WebSocketDisconnect(1000)

    async def go(kind):
        reg = registry()
        reg.model_manager = _Manager()
        sent: list[dict] = []
        session = RealtimeSession(_Connection(sent), reg)
        session._secret_kind = kind
        await asyncio.wait_for(session.run(), 10)
        return [e["type"] for e in sent]

    assert "error" not in asyncio.run(go("transcription"))
    assert "error" in asyncio.run(go("realtime"))


def test_the_session_holds_what_it_loaded_and_loads_it_again_after_being_idle():
    """B-073 with the held models of a voice session: load, hold, leave when idle, come back at the next turn."""

    class _Holding(_Manager):
        def __init__(self):
            super().__init__()
            self.held: list[list[str]] = []

        def hold_only(self, entries):
            self.held.append([e.model_id for e in entries])

        def session_shortfall(self):
            return 0

        async def get_engine(self, name):
            await self.load(name)

        async def load(self, name):
            self.entry.is_loaded, self.entry.engine = True, _ASR()

    reg = registry()
    reg.model_manager = manager = _Holding()
    reg.get_engine_for_model = manager.load
    sent: list[dict] = []
    audio = base64.b64encode(bytes(48000)).decode()

    async def turn(session):
        await session._handle_input_audio_buffer_append({"audio": audio})
        await session._handle_input_audio_buffer_commit({})

    async def go():
        session = RealtimeSession(_Socket(sent), reg)
        session._secret_kind = "transcription"
        await session._handle_session_update(
            {
                "session": {
                    "input_audio_transcription": {"model": "asr-model"},
                    "turn_detection": None,
                }
            }
        )
        await turn(session)
        first = manager.held[-1]
        # idle: the session let its models go and another request unloaded this one
        session._models_left, manager.entry.is_loaded = tuple(first), False
        await turn(session)
        return first

    assert asyncio.run(go()) == ["asr-model"]
    assert manager.entry.is_loaded
    assert [e["transcript"] for e in _of(sent, "transcription.completed")] == [
        "heard 1.0 s"
    ] * 2
