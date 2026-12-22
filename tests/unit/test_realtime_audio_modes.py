"""The scoring, noise and summary of scripts/research/realtime_audio_modes.py, without a server."""

import importlib.util
from pathlib import Path

import numpy as np

PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "realtime_audio_modes.py"
)
spec = importlib.util.spec_from_file_location("realtime_audio_modes", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_questions_are_balanced_and_answers_scored():
    langs = [lang for lang, _, _ in run.QUESTIONS]
    assert langs.count("en") == langs.count("zh") == 6
    assert run.right("It is Twelve.", ("12", "twelve"))
    assert not run.right("thirteen", ("12", "twelve"))
    assert not run.right("A woman.", ("man", "male"))
    assert not run.right("female", ("man", "male"))
    assert run.right("是女的", ("女",)) and run.right("Man", ("man",))


def test_noise_is_at_the_asked_level():
    t = np.linspace(0, 1, 24000)
    clean = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    noisy = run.add_noise(clean, 5.0, 1)
    ratio = 10 * np.log10(np.mean(clean**2) / np.mean((noisy - clean) ** 2))
    assert abs(ratio - 5) < 0.2
    assert len(run.as_bytes(noisy)) == 48000


def test_summary():
    rows = [
        {
            "mode": "direct",
            "lang": "en",
            "noise": "clean",
            "right": r,
            "first_audio_ms": ms,
        }
        for r, ms in ((True, 100), (False, 300))
    ]
    assert run.summary(rows) == {
        "direct en clean": {
            "right": 1,
            "of": 2,
            "failed": 0,
            "first_audio_ms_median": 200,
        }
    }
