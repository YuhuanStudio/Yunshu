"""A transcriber that takes audio as it arrives: words go out while the person speaks, the commit finishes them."""

from __future__ import annotations

import asyncio

import numpy as np

from yunshu_engine.asr_engine import ASREngine
from yunshu_engine.asr_live import LiveAudio, Resampler
from yunshu_gateway.realtime.live_transcript import LiveTurn


class _Session:
    """Gives one word per half second of 16 kHz audio."""

    input_sample_rate = 16000

    def __init__(self):
        self.heard = 0
        self.generated: list[int] = []
        self.closed = self.done = False

    def feed(self, samples):
        self.heard += len(samples)

    def close(self):
        self.closed = True

    def step(self):
        if len(self.generated) < self.heard // 8000:
            self.generated.append(len(self.generated))
            return [f" w{len(self.generated)}"]
        self.done = self.closed
        return []


class _Model:
    def __init__(self):
        self.sessions = []

    def create_streaming_session(self):
        self.sessions.append(_Session())
        return self.sessions[-1]


def _engine():
    engine = ASREngine("x")
    engine._model = _Model()
    return engine


def test_words_go_out_before_the_turn_ends_and_the_rest_at_the_end():
    engine = _engine()
    assert engine.can_stream_live
    deltas: list[str] = []

    async def send(delta):
        deltas.append(delta)

    async def go():
        turn = LiveTurn(engine, 24000, 0, send)
        buffer = bytearray()
        for _ in range(10):  # 1 s in 100 ms pieces
            buffer.extend(bytes(4800))
            turn.feed(buffer, 0)
            await asyncio.sleep(0.02)
        early = list(deltas)
        buffer.extend(bytes(24000))  # the last half second arrives with the commit
        turn.feed(buffer, 0)
        return early, await turn.finish(), turn

    early, text, turn = asyncio.run(go())
    assert early[:1] == ["w1"]
    assert text == "w1 w2 w3" and turn.sent == text == "".join(deltas)
    assert engine._model.sessions[0].heard == 24000  # 1.5 s at 16 kHz, nothing twice


def test_a_trimmed_buffer_is_not_fed_again():
    engine = _engine()

    async def send(delta):
        pass

    async def go():
        turn = LiveTurn(engine, 24000, 1000, send)
        turn.feed(bytearray(3000), 0)  # the first 1000 bytes are before the turn
        turn.feed(bytearray(2000), 2000)  # 2000 dropped, 1000 new
        await turn.finish()

    asyncio.run(go())
    assert engine._model.sessions[0].heard in range(995, 1006)  # 3000 B = 1500 -> 1000


def test_resampling_in_pieces_equals_resampling_at_once():
    x = np.sin(np.arange(2400) / 7).astype(np.float32)
    whole = Resampler(24000, 16000)(x)
    piecewise = Resampler(24000, 16000)
    parts = np.concatenate([piecewise(x[i : i + 101]) for i in range(0, 2400, 101)])
    assert len(parts) == len(whole) and np.allclose(parts, whole, atol=1e-6)


def test_live_audio_drops_a_stray_byte_and_nothing_after_close():
    async def go():
        audio = LiveAudio(16000)
        audio.feed(b"\x00\x40\x00")
        audio.close()
        audio.feed(b"\x00\x40")
        return audio.take()

    assert asyncio.run(go()).tolist() == [0.5]


def test_the_session_starts_at_speech_and_the_commit_takes_the_turn():
    """Through the real handlers: manual commit, deltas during the appends, one completed with the whole text."""
    import base64

    from tests.support.gateway_registry import registry
    from yunshu_gateway.realtime.session import RealtimeSession

    engine = _engine()
    reg = registry()
    entry = type("E", (), {"engine": engine, "is_loaded": True, "model_id": "live"})()
    reg.model_manager = type("M", (), {"list_entries": lambda self: [entry]})()
    sent: list[dict] = []

    class _Socket:
        async def send_json(self, data):
            sent.append(data)

        async def send_text(self, data):
            import json

            sent.append(json.loads(data))

    async def go():
        session = RealtimeSession(_Socket(), reg)
        session.session.turn_detection = None
        session.session.input_audio_transcription = {"model": "live"}
        session._secret_kind = "transcription"
        chunk = base64.b64encode(bytes(24000)).decode()  # 0.5 s
        for _ in range(3):
            await session._handle_input_audio_buffer_append({"audio": chunk})
            await asyncio.sleep(0.05)
        early = [e for e in sent if e["type"].endswith("transcription.delta")]
        await session._handle_input_audio_buffer_commit({})
        return early

    early = asyncio.run(go())
    assert early, sent
    done = [e for e in sent if e["type"].endswith("transcription.completed")]
    assert [e["transcript"] for e in done] == ["w1 w2 w3"]
    deltas = [e for e in sent if e["type"].endswith("transcription.delta")]
    assert "".join(e["delta"] for e in deltas) == "w1 w2 w3"
    assert {e["item_id"] for e in deltas} == {done[0]["item_id"]}
