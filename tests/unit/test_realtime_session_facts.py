"""A Realtime session says what its models can do, takes the speech model the client names, and that model's voices."""

import asyncio
from types import SimpleNamespace

import pytest

from yunshu_gateway.realtime.session import RealtimeSession
from yunshu_gateway.realtime.wire_ga import to_ga


class _Speech:
    def __init__(self, voices):
        self.voices = voices

    async def synthesize(self, **kw):
        return b""

    def list_voices(self):
        return self.voices


def _entry(model_id, engine, kind="TTS"):
    return SimpleNamespace(
        model_id=model_id,
        engine=engine,
        is_loaded=True,
        model_type=SimpleNamespace(name=kind),
    )


def _session():
    entries = [
        _entry("tts-a", _Speech(["a_one"])),
        _entry("kokoro", _Speech(["af_heart", "zf_xiaobei"])),
        _entry("chat", SimpleNamespace(_config={}), "LLM"),
    ]
    manager = SimpleNamespace(
        list_entries=lambda: entries,
        get_entry=lambda name: next((e for e in entries if e.model_id == name), None),
        hold_loaded=lambda entry: None,
    )
    registry = SimpleNamespace(model_manager=manager, get_engine=lambda: None)
    session = RealtimeSession(None, registry, dialect="ga")
    sent: list = []

    async def send_event(event):
        sent.append(event)

    session.send_event = send_event
    return session, sent


def _update(session, data):
    asyncio.run(
        session._handle_session_update({"type": "session.update", "session": data})
    )


def test_the_named_speech_model_speaks_and_its_voices_are_accepted():
    session, sent = _session()
    _update(session, {"voice": "af_heart", "x_yunshu_speech_model": "kokoro"})
    assert session.session.voice == "af_heart"
    assert session._speech_entry().model_id == "kokoro"
    said = session.session.to_dict()
    assert said["x_yunshu_speech_model"] == "kokoro"
    assert said["x_yunshu_voices"] == ["af_heart", "zf_xiaobei"]
    assert said["x_yunshu_model"] == {"hears_directly": False, "full_duplex": False}
    updated = next(e for e in sent if e["type"] == "session.updated")
    wire = to_ga(updated)[0]["session"]
    assert wire["x_yunshu_speech_model"] == "kokoro"
    assert wire["x_yunshu_model"] == said["x_yunshu_model"]


def test_a_model_that_does_not_speak_and_a_voice_it_lacks_are_refused():
    session, sent = _session()
    _update(session, {"x_yunshu_speech_model": "chat"})
    assert session.session.x_yunshu_speech_model is None
    assert any(e["type"] == "error" for e in sent)
    _update(session, {"voice": "af_heart"})  # the first model has no such voice
    assert session.session.voice != "af_heart"


@pytest.mark.parametrize("dialect", ["beta", "ga"])
def test_the_session_it_was_given_can_be_sent_back(dialect):
    session, sent = _session()
    session.dialect = dialect
    _update(session, {"x_yunshu_speech_model": "kokoro"})
    given = session.session.to_dict()
    if dialect == "ga":
        given = to_ga({"type": "session.updated", "session": given})[0]["session"]
    sent.clear()
    asyncio.run(session._handle_event({"type": "session.update", "session": given}))
    assert [e["type"] for e in sent] == ["session.updated"], sent
