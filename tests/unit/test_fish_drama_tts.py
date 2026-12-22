"""Drama-3 argument routing without loading a model."""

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
            chunk
            async for chunk in engine.synthesize_stream(
                "hello", voice="alloy", speed=1.2
            )
        ]
    finally:
        engine._executor.shutdown(wait=True)
    assert len([chunk for chunk in chunks if chunk.get("audio")]) == 2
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
        def generate(
            self, text, ref_audio=None, ref_text=None, stream=False, verbose=False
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
