"""PCM conversion guards, driven through the real encoders.

- The streaming TTS encoder (TTSEngine.synthesize_stream) maps NaN/Inf samples to valid int16 with no
  numpy cast warning, and full-scale +-1.0 to +-32767 (never wrapping).
- The ASR VAD pre-check converts a full-scale +1.0 float sample to +32767 (and -1.0 to -32767) (*32768 would wrap to -32768).
"""

from __future__ import annotations

import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine import asr_engine
from yunshu_engine.tts_engine import TTSEngine


class _Model:
    sample_rate = 24000

    def __init__(self, samples):
        self.samples = np.array(samples, dtype=np.float32)

    def generate(self, text, verbose=False, **kw):
        yield SimpleNamespace(audio=self.samples, text=text)


async def _stream_pcm(samples) -> np.ndarray:
    eng = TTSEngine("/models/test-tts")
    eng._model = _Model(samples)
    eng._running = True
    pcm = b""
    with warnings.catch_warnings():
        warnings.simplefilter(
            "error"
        )  # a numpy cast warning inside the encoder must fail the stream
        async for chunk in eng.synthesize_stream("hi"):
            assert "error" not in chunk, chunk
            pcm += chunk["audio"]
    return np.frombuffer(pcm[44:], dtype=np.int16)  # skip the streaming WAV header


@pytest.mark.asyncio
async def test_streaming_encoder_maps_nan_and_inf_to_valid_samples():
    out = await _stream_pcm([0.5, np.nan, np.inf, -np.inf, 0.0])
    assert out.tolist() == [16383, 0, 32767, -32767, 0]


@pytest.mark.asyncio
async def test_streaming_encoder_full_scale_does_not_wrap():
    out = await _stream_pcm([1.0, -1.0, 2.5, -2.5])
    assert out.tolist() == [32767, -32767, 32767, -32767]


class _SpyVAD:
    sample_rate = 16000
    frame_duration_ms = 30
    threshold = 1e9

    def __init__(self):
        self.frames: list[np.ndarray] = []

    def reset(self):
        pass

    def process_frame(self, frame_bytes, sample_rate=None):
        self.frames.append(np.frombuffer(frame_bytes, dtype=np.int16))
        return SimpleNamespace(is_speech=False, energy=0.0)


@pytest.mark.asyncio
async def test_vad_frames_use_32767_for_full_scale(tmp_path, monkeypatch):
    from mlx_audio import audio_io

    # a decoder (mp3 / float wav) can hand back exactly +-1.0 and beyond
    monkeypatch.setattr(
        audio_io,
        "read",
        lambda *a, **k: (np.array([1.0, -1.0, 1.7] * 160, dtype=np.float32), 16000),
    )
    p = tmp_path / "f.wav"
    p.write_bytes(
        b"RIFF" + b"\x00" * 40
    )  # content is irrelevant: the decoder is stubbed
    eng = asr_engine.ASREngine.__new__(asr_engine.ASREngine)
    eng._model = SimpleNamespace(generate=lambda *a, **k: None)
    eng._vad = _SpyVAD()
    eng._executor = ThreadPoolExecutor(max_workers=1)
    eng._stats_lock = threading.Lock()
    eng._transcribe_count = 0
    eng._total_transcribe_ms = 0.0
    out = await eng.transcribe(str(p))
    eng._executor.shutdown(wait=True)
    assert out["text"] == ""  # the spy VAD hears no speech
    assert eng._vad.frames, "the VAD pre-check never saw a frame"
    assert set(np.concatenate(eng._vad.frames).tolist()) == {32767, -32767}
