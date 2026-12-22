"""A voice sample sent as base64 is audio whatever digits it holds, and never ends up in an error text."""

from __future__ import annotations

import base64
import os
from pathlib import Path

import numpy as np
import pytest

from yunshu_engine.audio_wav import audio_to_wav_bytes, materialize_ref_audio

WAV = audio_to_wav_bytes(np.random.default_rng(0).uniform(-0.5, 0.5, 8000))


@pytest.mark.parametrize("prefix", ["", "data:audio/wav;base64,"])
def test_base64_with_slashes_becomes_a_file(prefix):
    text = base64.b64encode(WAV).decode()
    assert "/" in text
    path, tmp = materialize_ref_audio(prefix + text)
    try:
        assert path == tmp and Path(path).read_bytes() == WAV
    finally:
        os.unlink(path)


def test_a_file_stays_where_it_is(tmp_path):
    f = tmp_path / "voice.wav"
    f.write_bytes(WAV)
    assert materialize_ref_audio(str(f)) == (str(f), None)


@pytest.mark.parametrize(
    "value",
    ["/no/such/voice.wav", "voice", base64.b64encode(b"plain text " * 9000).decode()],
)
def test_anything_else_is_the_callers_error_and_is_not_quoted_in_full(value):
    with pytest.raises(ValueError, match="neither an existing file") as e:
        materialize_ref_audio(value)
    assert len(str(e.value)) < 300


def test_nothing_is_nothing():
    assert materialize_ref_audio(None) == (None, None)
