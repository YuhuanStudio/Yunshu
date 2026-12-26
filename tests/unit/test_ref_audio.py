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


def test_a_relative_path_names_a_file_of_the_media_directory_only(
    tmp_path, monkeypatch
):
    """It was opened below the directory the server runs in, whatever lay there."""
    media, cwd = tmp_path / "media", tmp_path / "cwd"
    (cwd / "private").mkdir(parents=True)
    (media / "voices").mkdir(parents=True)
    (cwd / "private" / "a.wav").write_bytes(WAV)
    (media / "voices" / "b.wav").write_bytes(WAV)
    (media / "out.wav").symlink_to(cwd / "private" / "a.wav")
    monkeypatch.setenv("YUNSHU_MEDIA_DIR", str(media))
    monkeypatch.chdir(cwd)
    path, tmp = materialize_ref_audio("voices/b.wav")
    assert Path(path).samefile(media / "voices" / "b.wav") and tmp is None
    for other in ("private/a.wav", "out.wav"):
        with pytest.raises(ValueError, match="neither an existing file"):
            materialize_ref_audio(other)
    monkeypatch.setenv("YUNSHU_ALLOW_LOCAL_FILES", "1")
    assert materialize_ref_audio("private/a.wav") == ("private/a.wav", None)


@pytest.mark.parametrize("stream", [False, True])
def test_a_recording_that_cannot_be_read_leaves_no_file_and_stops_nobody(
    monkeypatch, stream
):
    """It is decoded on a worker thread, where the temporary file is deleted afterwards whatever happens."""
    import asyncio
    import threading

    from tests.unit.test_tts_named_voices import _engine
    from yunshu_engine import tts_engine

    seen = {}

    def unreadable(model, ref):
        seen.update(path=ref, thread=threading.current_thread())
        assert Path(ref).exists()
        raise RuntimeError("cannot decode")

    monkeypatch.setattr(tts_engine, "_reference", unreadable)
    engine = _engine(["text", "voice", "ref_audio"], "fish_qwen3_omni")
    engine._stats_lock = threading.Lock()
    engine._stream_count = engine._total_stream_ms = 0
    ref = base64.b64encode(WAV).decode()

    async def main():
        if stream:
            return [c async for c in engine.synthesize_stream("hi", ref_audio=ref)]
        with pytest.raises(RuntimeError, match="cannot decode"):
            await engine.synthesize("hi", ref_audio=ref)

    chunks = asyncio.run(main())
    if stream:
        assert chunks[-1]["is_final"] and "cannot decode" in chunks[-1]["error"]
    assert not Path(seen["path"]).exists()
    assert seen["thread"] is not threading.main_thread()
