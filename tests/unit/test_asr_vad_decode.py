"""The ASR VAD pre-gate decodes the clip with the audio library's audio_io (one decoder, not our own WAV walker):
every WAV shape the old chunk walker handled still reaches the gate, and an undecodable file skips it."""

from __future__ import annotations

import asyncio
import struct
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from yunshu_engine.asr_engine import ASREngine
from yunshu_engine.audio_wav import make_wav_header

SR = 16000


class _CountVAD:
    sample_rate = 16000
    frame_duration_ms = 30
    threshold = 0.01

    def __init__(self):
        self.frames = 0
        self.peak = 0.0

    def reset(self):
        pass

    def process_frame(self, frame_bytes, sample_rate=None):
        self.frames += 1
        x = np.frombuffer(frame_bytes, dtype=np.int16) / 32768.0
        e = float(np.sqrt(np.mean(x**2))) if len(x) else 0.0
        self.peak = max(self.peak, e)
        return SimpleNamespace(is_speech=False, energy=e)


def _tone(seconds=1.0, amp=0.4, sr=SR):
    t = np.arange(int(sr * seconds)) / sr
    return np.sin(2 * np.pi * 440 * t) * amp


def _pcm16(x):
    return (x * 32767).astype("<i2").tobytes()


def _wav(fmt_bits, channels, sr, data, declared=None):
    n = len(data) if declared is None else declared
    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack(
            "<IHHIIHH",
            16,
            1,
            channels,
            sr,
            sr * channels * fmt_bits // 8,
            channels * fmt_bits // 8,
            fmt_bits,
        )
        + b"data"
        + struct.pack("<I", n)
        + data
    )


def _run(path, vad):
    eng = ASREngine("whisper-small")
    eng._vad = vad
    eng._model = MagicMock()
    eng._model.generate = MagicMock(
        return_value=SimpleNamespace(text="hi", language="en", segments=[])
    )
    out = asyncio.run(eng.transcribe(str(path)))
    return out, eng._model.generate.called


def _pcm24(x):
    v = (x * 8388607).astype(np.int32)
    return b"".join(int(s).to_bytes(3, "little", signed=True) for s in v)


@pytest.mark.parametrize(
    "name,blob",
    [
        ("pcm16", _wav(16, 1, SR, _pcm16(_tone()))),
        ("pcm24", _wav(24, 1, SR, _pcm24(_tone()))),
        ("stereo", _wav(16, 2, SR, _pcm16(np.repeat(_tone(), 2)))),
        ("rate44k", _wav(16, 1, 44100, _pcm16(_tone(sr=44100)))),
        ("streamed0", None),
        ("streamedFF", None),
    ],
)
def test_the_gate_sees_the_audio_of_each_wav_shape(tmp_path, name, blob):
    if blob is None:
        declared = 0 if name == "streamed0" else 0xFFFFFFFF
        head = bytearray(make_wav_header(0, SR, 1, streaming=True))
        head[40:44] = struct.pack("<I", declared)
        blob = bytes(head) + _pcm16(_tone())
    p = tmp_path / f"{name}.wav"
    p.write_bytes(blob)
    vad = _CountVAD()
    out, called = _run(p, vad)
    assert vad.frames > 0 and vad.peak > 0.1, name
    assert called and out["text"] == "hi"
    assert out["duration"] == pytest.approx(1.0, abs=0.05)


def test_silence_is_gated(tmp_path):
    p = tmp_path / "s.wav"
    p.write_bytes(_wav(16, 1, SR, _pcm16(np.zeros(SR))))
    out, called = _run(p, _CountVAD())
    assert out["text"] == "" and not called


def test_an_undecodable_file_skips_the_gate_and_reaches_the_model(tmp_path):
    p = tmp_path / "g.wav"
    p.write_bytes(b"not audio at all" * 50)
    vad = _CountVAD()
    _out, called = _run(p, vad)
    assert vad.frames == 0 and called
