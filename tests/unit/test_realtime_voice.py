"""A saved voice named by the session, and one voice per session for a model that has none of its own."""

import io
import json
import wave
from types import SimpleNamespace

import pytest

from yunshu_gateway.realtime import voice as voices
from yunshu_gateway.realtime.session import RealtimeSession
from yunshu_gateway.realtime.session_config import SessionConfig
from yunshu_gateway.routers.voices import put_record


def test_session_voice_accepts_a_saved_voice_in_either_form():
    config = SessionConfig()
    config.update({"voice": {"id": "voice_abc"}})
    assert config.voice == "voice_abc" and not config.last_errors
    config.update({"voice": "nobody"})
    assert config.last_errors and config.voice == "voice_abc"


def drama(**kw):
    return SimpleNamespace(
        has_named_voices=False, clone_blocker=lambda _t: None, is_loaded=True, **kw
    )


def test_only_the_default_voice_of_a_model_without_voices_is_kept():
    assert voices.SessionVoice.wanted(drama(), "alloy")
    assert not voices.SessionVoice.wanted(drama(), "echo")
    assert not voices.SessionVoice.wanted(SimpleNamespace(), "alloy")
    kept = voices.SessionVoice()
    kept.keep(b"\0\0" * 100, 24000, "too short")
    kept.keep(b"\0\0" * 24000 * 61, 24000, "too long")
    assert kept.arguments() == {}
    kept.keep(b"\0\0" * 24000, 24000, "first")
    kept.keep(b"\1\0" * 24000, 24000, "second")
    arguments = kept.arguments()
    assert arguments["ref_text"] == "first"
    with wave.open(arguments["ref_audio"]) as w:
        assert w.getnframes() == 24000
    kept.close()
    assert kept.arguments() == {}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path))


def enroll(owner):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\0\0" * 2400)
    consent = put_record(out.getvalue(), {"object": "audio.voice_consent"}, owner)
    record = {"object": "audio.voice", "_consent": consent["id"], "_ref_text": "hi"}
    return put_record(out.getvalue(), json.loads(json.dumps(record)), owner)["id"]


def test_a_saved_voice_is_its_owners_reference(store):
    identifier = enroll("key:1")
    session = RealtimeSession.__new__(RealtimeSession)
    session._access = ("key:1", False)
    assert session._saved_voice_problem(identifier) is None
    name, arguments = session._reference_for(drama(), identifier)
    assert name == "alloy" and arguments["ref_text"] == "hi"
    session._access = ("key:2", False)
    assert "not found" in session._saved_voice_problem(identifier)


def test_speech_takes_a_saved_voice_as_a_string_too(store):
    from yunshu_gateway.routers.audio import TTSRequest
    from yunshu_gateway.routers.voices import resolve_voice

    identifier = enroll("owner")
    request = TTSRequest(model="m", input="x", voice=identifier)
    out = resolve_voice(request, drama())
    assert out.voice == "alloy" and out.ref_text == "hi" and out.ref_audio


@pytest.mark.asyncio
async def test_a_voice_that_is_gone_is_said_once_and_the_reply_is_still_spoken(store):
    import asyncio

    spoken = []

    async def synthesize_stream(text, voice=None, **kwargs):
        spoken.append((voice, kwargs.get("ref_audio")))
        yield {"audio": b"\0\0" * 240, "is_final": False}

    tts = drama(synthesize=None, synthesize_stream=synthesize_stream)
    session = RealtimeSession.__new__(RealtimeSession)
    session.session = SimpleNamespace(
        voice="voice_gone", output_audio_format="pcm16", speed=1.0
    )
    session.registry = SimpleNamespace(
        model_manager=SimpleNamespace(
            list_entries=lambda: [SimpleNamespace(is_loaded=True, engine=tts)]
        )
    )
    session._access = ("key:1", False)
    session._cancel_event = None
    session._send_lock = asyncio.Lock()
    sent = []

    async def send(event):
        sent.append(event)

    session.send_event = send
    for _ in range(2):
        await session._synthesize_audio_response("resp", "item", "hello")
    errors = [e for e in sent if e["type"] == "error"]
    assert [e["error"]["code"] for e in errors] == ["voice_unavailable"]
    assert spoken == [("alloy", None)] * 2
    assert sum(e["type"] == "response.audio.delta" for e in sent) >= 2


@pytest.mark.asyncio
async def test_a_failed_synthesis_is_said():
    import asyncio

    async def synthesize_stream(text, voice=None):
        yield {"audio": b"", "error": "/private/path went wrong", "is_final": True}

    tts = SimpleNamespace(synthesize=None, synthesize_stream=synthesize_stream)
    session = RealtimeSession.__new__(RealtimeSession)
    session.session = SimpleNamespace(
        voice="alloy", output_audio_format="pcm16", speed=1.0
    )
    session.registry = SimpleNamespace(
        model_manager=SimpleNamespace(
            list_entries=lambda: [SimpleNamespace(is_loaded=True, engine=tts)]
        )
    )
    session._cancel_event = None
    session._send_lock = asyncio.Lock()
    sent = []

    async def send(event):
        sent.append(event)

    session.send_event = send
    await session._synthesize_audio_response("resp", "item", "hello")
    errors = [e["error"] for e in sent if e["type"] == "error"]
    assert [e["code"] for e in errors] == ["speech_failed"]
    assert "/private" not in errors[0]["message"]


def speaking(tts):
    import asyncio

    session = RealtimeSession.__new__(RealtimeSession)
    session.session = SimpleNamespace(
        voice="alloy", output_audio_format="pcm16", speed=1.0
    )
    session.registry = SimpleNamespace(
        model_manager=SimpleNamespace(
            list_entries=lambda: [SimpleNamespace(is_loaded=True, engine=tts)]
        )
    )
    session._cancel_event = None
    session._send_lock = asyncio.Lock()
    session.sent = []

    async def send(event):
        session.sent.append(event)

    session.send_event = send
    return session


async def raising_stream(text, voice=None):
    raise ValueError("unknown voice '/private/voices/x'")
    yield  # an async generator that fails before its first chunk


async def raising(text, voice=None):
    raise ImportError("install the zh package")


async def nothing(text, voice=None):
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tts, said",
    [
        (SimpleNamespace(synthesize=None, synthesize_stream=raising_stream), "failed"),
        (SimpleNamespace(synthesize=raising), "install the zh package"),
        (SimpleNamespace(synthesize=nothing), "failed"),
    ],
)
async def test_every_way_to_get_no_speech_is_said(tts, said):
    """B-514: an exception before the first chunk and an engine without streaming sent only audio.done."""
    session = speaking(tts)
    await session._synthesize_audio_response("resp", "item", "hello")
    errors = [e["error"] for e in session.sent if e["type"] == "error"]
    assert [e["code"] for e in errors] == ["speech_failed"]
    assert said in errors[0]["message"] and "/private" not in errors[0]["message"]
    assert session.sent[-1]["type"] == "response.audio.done"
