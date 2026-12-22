"""The clip building and scoring of scripts/research/fish_thinker_run.py, without a server."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "fish_thinker_run.py"
)
spec = importlib.util.spec_from_file_location("fish_thinker_run", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


@pytest.mark.parametrize("seconds", [8, 60])
def test_a_clip_is_exact_and_ends_in_the_whole_sentence(seconds):
    speech = np.linspace(0.1, 0.5, 16000, dtype=np.float32)
    filler = np.full(5 * 16000, 0.2, np.float32)
    clip = run.build_clip(speech, filler, seconds, 3)
    assert len(clip) == seconds * 16000
    assert np.array_equal(clip[-16000:], speech)
    assert not clip[: 3 * 640].any()
    assert bool(clip[3 * 640]) is (seconds == 60)
    with pytest.raises(ValueError):
        run.build_clip(np.ones(9 * 16000), filler, 8, 0)


def test_answers():
    assert run.right("It moved to Thursday.", ("thursday",))
    assert not run.right("Tuesday", ("thursday",))
