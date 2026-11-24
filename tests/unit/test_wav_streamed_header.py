"""A streamed WAV (data size 0 / 0xFFFFFFFF, as make_wav_header(streaming=True) and ffmpeg pipes write) is audio, not an empty
clip with an absurd duration."""

from __future__ import annotations

import asyncio
import struct
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from yunshu_engine.asr_engine import ASREngine
from yunshu_engine.audio_wav import make_wav_header, wav_audio_duration_s

SR = 16000


def _pcm(seconds: float) -> bytes:
    t = np.arange(int(SR * seconds)) / SR
    return (np.sin(2 * np.pi * 440 * t) * 12000).astype("<i2").tobytes()


def _streamed(path, seconds: float, declared: int):
    head = bytearray(make_wav_header(0, SR, 1, streaming=True))
    head[40:44] = struct.pack("<I", declared)
    path.write_bytes(bytes(head) + _pcm(seconds))
    return str(path)


@pytest.mark.parametrize("declared", [0, 0xFFFFFFFF])
def test_streamed_header_duration_is_the_audio_that_follows(tmp_path, declared):
    d = wav_audio_duration_s(_streamed(tmp_path / "s.wav", 1.5, declared))
    assert d == pytest.approx(1.5, abs=0.01)


def test_truncated_file_is_clamped_to_what_is_there(tmp_path):
    p = tmp_path / "t.wav"
    head = bytearray(make_wav_header(SR * 2 * 10, SR, 1))  # claims 10 s
    p.write_bytes(bytes(head) + _pcm(1.0))
    assert wav_audio_duration_s(str(p)) == pytest.approx(1.0, abs=0.01)


def test_empty_wav_stays_empty(tmp_path):
    p = tmp_path / "e.wav"
    p.write_bytes(make_wav_header(0, SR, 1))
    assert wav_audio_duration_s(str(p)) == 0


def test_a_streamed_wav_reaches_the_model(tmp_path):
    engine = ASREngine("whisper-small")
    engine._model = MagicMock()
    engine._model.generate = MagicMock(
        return_value=SimpleNamespace(text="hello", language="en", segments=[])
    )
    out = asyncio.run(engine.transcribe(_streamed(tmp_path / "s.wav", 1.0, 0)))
    engine._model.generate.assert_called_once()
    assert out["text"] == "hello" and out["duration"] == pytest.approx(1.0, abs=0.01)
