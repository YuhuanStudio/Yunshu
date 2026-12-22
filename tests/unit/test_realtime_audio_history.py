"""A clip counts the tokens it takes, and audio a client sends is held under the history limit."""

import base64
from types import SimpleNamespace

import pytest

from yunshu_engine.engine import Engine
from yunshu_engine.tokens import count_message_tokens
from yunshu_gateway.realtime import heard_audio, session_config
from yunshu_gateway.realtime.conversation import Conversation
from yunshu_gateway.realtime.session import RealtimeSession


def hearing(**processor):
    engine = Engine.__new__(Engine)
    engine._processor = SimpleNamespace(**processor)
    return engine


def test_a_clip_takes_the_tokens_its_processor_says():
    assert hearing(audio_tokens=lambda n: n // 1000).audio_tokens(8.0) == 128
    gemma = hearing(audio_ms_per_token=40, audio_seq_length=750)
    assert gemma.audio_tokens(8.0) == 200
    assert gemma.audio_tokens(600.0) == 750  # it cuts a clip there
    assert hearing().audio_tokens(8.0) == 200
    from yunshu_engine.arch.fish_omni.processor import FishThinkerProcessor

    fish = hearing()
    fish._processor = FishThinkerProcessor(SimpleNamespace())
    assert fish.audio_tokens(60.0) == 780


def session(truncation="auto"):
    s = RealtimeSession.__new__(RealtimeSession)
    s.session = SimpleNamespace(
        truncation=truncation, model="m", input_audio_format="pcm16"
    )
    s.conversation = Conversation("c")
    return s


def test_the_window_is_fitted_by_the_length_of_each_recording(monkeypatch):
    from yunshu_gateway import streaming

    monkeypatch.setattr(streaming, "get_max_context_window", lambda *a: 1000)
    engine = hearing(audio_ms_per_token=40)

    def turn(seconds):
        wav = heard_audio.wav_of(b"\0\0" * int(seconds * 8000), 8000)
        return {"role": "user", "content": [heard_audio.audio_part(wav)]}

    fits = [turn(1), turn(1), turn(1)]  # 25 tokens each, not 576
    assert session()._fit_to_window(fits, 100, engine) == fits
    over = [turn(30), turn(30)]  # 750 tokens each
    assert session()._fit_to_window(over, 100, engine) == over[1:]
    assert count_message_tokens(over) < 1200  # without a counter: the flat estimate


@pytest.mark.asyncio
async def test_a_clients_audio_is_refused_past_the_history_limit(monkeypatch):
    monkeypatch.setattr(session_config, "_max_input_audio_bytes", lambda: 1000)
    s = session()
    s._semantic = None
    sent = []

    async def send(event):
        sent.append(event)

    s.send_event = send
    clip = base64.b64encode(b"\1\0" * 300).decode()  # 800 characters

    def create(i):
        part = {"type": "input_audio", "audio": clip}
        item = {"id": f"i{i}", "type": "message", "role": "user", "content": [part]}
        return s._handle_conversation_item_create({"item": item})

    for i in range(8):
        await create(i)
    assert len(s.conversation.items) == 7  # 6 * 1000 characters hold seven
    errors = [e["error"]["code"] for e in sent if e["type"] == "error"]
    assert errors == ["audio_history_full"]
    # an item that was heard holds its audio once, and deleting one makes room
    first = s.conversation.items[0]
    assert s._item_wav(first) and "audio" not in first.content[0]
    s.conversation.items.pop(0)
    await create(9)
    assert s.conversation.items[-1].item_id == "i9"
