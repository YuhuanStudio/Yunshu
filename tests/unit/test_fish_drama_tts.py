"""Drama-3 argument routing without loading a model."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine.tts_engine import TTSEngine


class DramaStub:
    config = SimpleNamespace(model_type="fish_drama3")
    sample_rate = 24000

    def __init__(self):
        self.calls = []

    def generate(
        self,
        text,
        ref_audio=None,
        max_tokens=None,
        stream=False,
        streaming_interval=0.32,
        speed=1.0,
        instruct=None,
        verbose=False,
    ):
        self.calls.append(
            dict(
                text=text,
                ref_audio=ref_audio,
                max_tokens=max_tokens,
                stream=stream,
                speed=speed,
                instruct=instruct,
            )
        )
        yield SimpleNamespace(audio=np.zeros(32, dtype=np.float32), text=text)
        if stream:
            yield SimpleNamespace(audio=np.zeros(32, dtype=np.float32), text="")


def engine_for(model):
    engine = TTSEngine.__new__(TTSEngine)
    engine._model = model
    engine._model_path = ""
    engine._executor = ThreadPoolExecutor(max_workers=1)
    engine._stats_lock = threading.Lock()
    engine._synth_count = engine._stream_count = 0
    engine._total_synth_ms = engine._total_stream_ms = 0.0
    return engine


@pytest.mark.asyncio
async def test_drama_stream_requests_incremental_audio_without_unsupported_defaults():
    model = DramaStub()
    engine = engine_for(model)
    try:
        chunks = [
            chunk async for chunk in engine.synthesize_stream("hello", voice="alloy")
        ]
        # at another speed the engine resamples, which only a whole segment survives
        faster = [
            chunk
            async for chunk in engine.synthesize_stream(
                "hello", voice="alloy", speed=1.2
            )
        ]
    finally:
        engine._executor.shutdown(wait=True)
    assert len([chunk for chunk in chunks if chunk.get("audio")]) == 2
    assert len([chunk for chunk in faster if chunk.get("audio")]) == 1
    assert model.calls.pop()["stream"] is False
    assert model.calls == [
        dict(
            text="hello",
            ref_audio=None,
            max_tokens=None,
            stream=True,
            speed=1.0,
            instruct=None,
        )
    ]


@pytest.mark.asyncio
async def test_drama_nonstream_avoids_unsupported_voice_and_speed_arguments():
    model = DramaStub()
    engine = engine_for(model)
    try:
        wav = await engine.synthesize("hello", voice="alloy", speed=1.2)
    finally:
        engine._executor.shutdown(wait=True)
    assert wav.startswith(b"RIFF")
    assert model.calls == [
        dict(
            text="hello",
            ref_audio=None,
            max_tokens=None,
            stream=False,
            speed=1.0,
            instruct=None,
        )
    ]


def test_drama_reference_requires_transcript():
    engine = engine_for(DramaStub())
    try:
        assert "requires ref_text" in engine.clone_blocker(None)
        assert engine.clone_blocker("a transcript") is None
    finally:
        engine._executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_drama_unknown_named_voice_is_not_silently_ignored():
    engine = engine_for(DramaStub())
    try:
        with pytest.raises(ValueError, match="no named voice packs"):
            await engine.synthesize("hello", voice="nova")
    finally:
        engine._executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_drama_stream_passes_reference_audio_and_transcript(tmp_path):
    class ReferenceStub(DramaStub):
        preserve_ref_audio_path = True  # as Drama-3 says: it reads the file itself

        def generate(
            self,
            text,
            ref_audio=None,
            ref_text=None,
            stream=False,
            streaming_interval=0.32,
            verbose=False,
        ):
            self.calls.append((text, ref_audio, ref_text, stream))
            yield SimpleNamespace(audio=np.zeros(32, dtype=np.float32), text=text)

    audio = tmp_path / "voice.wav"
    audio.write_bytes(b"fixture")
    model = ReferenceStub()
    engine = engine_for(model)
    try:
        chunks = [
            chunk
            async for chunk in engine.synthesize_stream(
                "hello", voice="custom", ref_audio=str(audio), ref_text="reference"
            )
        ]
    finally:
        engine._executor.shutdown(wait=True)
    assert chunks[0].get("audio")
    assert model.calls == [("hello", str(audio), "reference", True)]


class SharedCodecStub(DramaStub):
    """Like Drama-3: generate() resets decoder state that lives on the model, then decodes chunk by chunk."""

    def __init__(self):
        super().__init__()
        self.owner = None
        self.clobbered = []

    def generate(self, text, stream=False, streaming_interval=0.32, verbose=False):
        self.owner = text
        for _ in range(4):
            if self.owner != text:
                self.clobbered.append(text)
            yield SimpleNamespace(audio=np.zeros(32, dtype=np.float32), text=text)


@pytest.mark.asyncio
async def test_concurrent_drama_streams_do_not_share_the_codec_state():
    model = SharedCodecStub()
    engine = engine_for(model)

    async def run(text):
        return [c async for c in engine.synthesize_stream(text, voice="alloy")]

    try:
        a, b, wav = await asyncio.gather(
            run("a"), run("b"), engine.synthesize("c", voice="alloy")
        )
    finally:
        engine._executor.shutdown(wait=True)
    assert model.clobbered == []
    assert len(a) == len(b) == 5 and wav.startswith(b"RIFF")


@pytest.mark.asyncio
async def test_a_drama_stream_closed_half_way_lets_the_next_one_run():
    engine = engine_for(SharedCodecStub())
    try:
        first = engine.synthesize_stream("a", voice="alloy")
        await anext(first)
        await first.aclose()
        rest = await asyncio.wait_for(engine.synthesize("b", voice="alloy"), 5)
    finally:
        engine._executor.shutdown(wait=True)
    assert rest.startswith(b"RIFF")


@pytest.mark.parametrize("model_type, described", [("fish_drama3", False), ("x", True)])
def test_the_speech_route_makes_up_no_voice_description_for_drama(
    model_type, described
):
    from yunshu_gateway.routers.audio import TTSRequest, _speech_instruct

    model = DramaStub()
    model.config = SimpleNamespace(model_type=model_type)
    engine = engine_for(model)
    req = TTSRequest(model="m", input="hello")
    try:
        assert (_speech_instruct(req, engine) is not None) is described
        assert engine.splits_long_text is not described
        assert _speech_instruct(req.model_copy(update={"instruct": "i"}), engine) == "i"
    finally:
        engine._executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_a_listener_that_stops_reading_does_not_hold_up_the_next_one():
    engine = engine_for(SharedCodecStub())
    try:
        slow = engine.synthesize_stream("a", voice="alloy")
        await anext(slow)  # and reads no further
        other = await asyncio.wait_for(engine.synthesize("b", voice="alloy"), 5)
        rest = [chunk async for chunk in slow]
    finally:
        engine._executor.shutdown(wait=True)
    assert other.startswith(b"RIFF") and len(rest) == 4


@pytest.mark.asyncio
async def test_after_a_cancel_nothing_read_ahead_is_handed_out():
    engine = engine_for(SharedCodecStub())
    cancel = asyncio.Event()
    try:
        stream = engine.synthesize_stream("a", voice="alloy", cancel_event=cancel)
        await anext(stream)
        await asyncio.sleep(0.2)  # the rest is made and waits
        cancel.set()
        rest = [chunk async for chunk in stream]
    finally:
        engine._executor.shutdown(wait=True)
    assert [c for c in rest if c.get("audio")] == []
