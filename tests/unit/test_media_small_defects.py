"""Small media defects (B-235): the Whisper processor's repo name, a model loaded after the first Realtime probe,
videos an earlier process left behind."""

from __future__ import annotations

import os
import time

from fastapi import HTTPException

from yunshu_engine.asr_engine import _whisper_base_name
from yunshu_gateway.realtime import response_omni
from yunshu_gateway.routers import omni
from yunshu_gateway.routers.videos import VideoStore


def test_the_whisper_repo_name_loses_every_suffix():
    assert _whisper_base_name("whisper-large-v3-mlx-4bit") == "whisper-large-v3"
    assert _whisper_base_name("whisper-small-mlx") == "whisper-small"
    assert _whisper_base_name("whisper-tiny") == "whisper-tiny"


def test_no_speaking_model_yet_is_asked_again(monkeypatch):
    monkeypatch.setattr(response_omni, "_OMNI_SPEECH_READY", None)
    answers = [HTTPException(503, "nothing"), None]

    class _Engine:
        model = object()

        def can_speak(self):
            return True

    def get(registry):
        exc = answers.pop(0)
        if exc:
            raise exc
        return _Engine()

    monkeypatch.setattr(omni, "_get_omni_engine", get)
    assert response_omni._omni_speech_ready(object()) is False
    assert response_omni._omni_speech_ready(object()) is True


def test_old_videos_no_job_names_are_removed(tmp_path):
    old, fresh, other = (
        tmp_path / "video_a.mp4",
        tmp_path / "video_b.mp4",
        tmp_path / "keep.mp4",
    )
    for p in (old, fresh, other):
        p.write_bytes(b"x")
    past = time.time() - 48 * 3600
    os.utime(old, (past, past))
    os.utime(other, (past, past))
    VideoStore(str(tmp_path)).root()
    assert not old.exists() and fresh.exists() and other.exists()
