import importlib.util
import wave
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "cohere_asr_profile",
    Path(__file__).parents[2] / "scripts/research/cohere_asr_profile.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_stages_split_the_wall_by_the_models_seams():
    marks = [("features0", 1.0), ("features1", 1.5), ("encoded", 3.0)]
    marks += [("features0", 4.0), ("features1", 4.25), ("encoded", 5.0)]
    got = probe.stages(marks, 0.0, 7.0)
    assert got == {
        "audio_and_cuts": 1.0,
        "features": 0.75,
        "encoder": 2.25,
        "decode": 3.0,
        "rest": 0.0,
    }


def test_a_missing_mark_is_a_failure():
    with pytest.raises(RuntimeError):
        probe.stages([("features0", 1.0)], 0.0, 2.0)


def test_chinese_is_compared_without_punctuation_or_spaces():
    assert probe.plain("这 并不是，告别。") == "这并不是告别"


def test_the_long_recording_joins_clips_with_silence(tmp_path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(32000))  # 1 s
    rows = [{"file": str(path), "ref": "甲"}] * 5
    got = probe.long_zh(rows, tmp_path / "long.wav", seconds=3.0)
    assert got["ref"] == "甲甲" and got["sec"] == 3.0
