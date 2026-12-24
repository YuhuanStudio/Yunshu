import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "live_transcript_probe",
    Path(__file__).parents[2] / "scripts/research/live_transcript_probe.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

D = "conversation.item.input_audio_transcription.delta"
C = "conversation.item.input_audio_transcription.completed"


def test_times_are_measured_from_the_start_and_end_of_speech():
    got = probe.summarize([(11.0, D, "a"), (20.5, D, "b"), (20.7, C, "ab")], 10, 20)
    assert (got["deltas"], got["before_end"], got["first_after_start_s"]) == (2, 1, 1.0)
    assert (got["last_delta_after_end_s"], got["completed_after_end_s"]) == (0.5, 0.7)


def test_no_transcript_is_a_failure():
    with pytest.raises(RuntimeError):
        probe.summarize([(1.0, "error", "")], 0, 1)


def test_rate_counts_only_the_window():
    assert probe.rate_between([(1, 10), (2, 10), (9, 99)], 0, 4) == 5.0
