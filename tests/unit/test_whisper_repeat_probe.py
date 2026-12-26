import importlib.util
import wave
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "whisper_repeat_probe",
    Path(__file__).parents[2] / "scripts/research/whisper_repeat_probe.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_the_clip_is_cut_to_its_first_seconds(tmp_path):
    path = probe.write(tmp_path / "a.wav", bytes(64000), 16000)
    pcm, rate = probe.first_seconds(path, 1.0)
    assert (len(pcm), rate) == (32000, 16000)
    with wave.open(path, "rb") as w:
        assert w.getnframes() == 32000
