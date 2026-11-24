"""audio DSP robustness (the core STFT/overlap-add/pitch/WAV math was verified
clean; these are edge/numeric guards).

- sts_engine._load_audio crashed on a truncated / odd-length WAV PCM data chunk
  (np.frombuffer "buffer size must be a multiple of element size", and the channel
  reshape) → enhance/separate/transform 500'd on a short upload. asr_engine.py
  already guarded this; sts was the un-propagated sibling. Now truncates to the
  element/frame boundary.
- NaN/Inf audio samples passed np.clip unchanged → NaN.astype(int16)=0 with a
  RuntimeWarning (silent click + log noise). Now nan_to_num before clip in all THREE
  encoders .
- the VAD frame conversion used *32768 (full-scale +1.0 → 32768 wraps to -32768); now
  *32767 like every other conversion.
"""

from __future__ import annotations

import struct
import warnings

import numpy as np

from yunshu_engine import audio_wav


def _wav(data: bytes, sr=16000, ch=1, bps=16) -> bytes:
    br = sr * ch * bps // 8
    ba = ch * bps // 8
    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, ch, sr, br, ba, bps)
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )


def test_audio_to_wav_bytes_guards_nan_inf():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any RuntimeWarning → failure
        out = audio_wav.audio_to_wav_bytes(
            np.array([0.5, np.nan, np.inf, -np.inf, -0.5], dtype=np.float32), 16000
        )
    assert len(out) > 44  # valid WAV (header + data)
