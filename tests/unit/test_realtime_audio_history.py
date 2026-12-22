"""A clip counts the tokens it takes when the conversation is fitted to the window (B-512)."""

from types import SimpleNamespace

from yunshu_engine.engine import Engine
from yunshu_engine.tokens import count_message_tokens
from yunshu_gateway.realtime import heard_audio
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
