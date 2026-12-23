"""The latency split of scripts/research/fish_live_check.py, without a server."""

import importlib.util
from pathlib import Path

import numpy as np

PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "fish_live_check.py"
)
spec = importlib.util.spec_from_file_location("fish_live_check", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_the_parts_add_up_to_the_wait_the_user_has():
    events = [
        (10.5, "input_audio_buffer.speech_stopped"),
        (11.0, "response.created"),
        (11.2, run.WORDS),
        (12.0, run.WORDS),
        (13.0, run.AUDIO),
    ]
    got = run.breakdown(10.0, events)
    assert [got[k] for k in run.PARTS] == [500, 500, 200, 800, 1000]
    assert got["total"] == 3000
    # a reply drafted ahead and released at the turn end: only the detector's wait is left
    released = [(10.6, k) for _, k in events]
    got = run.breakdown(10.0, released)
    assert got["total"] == 600 and got["turn_detected"] == 600
    assert run.medians([got])["total"] == 600


def test_the_clip_ends_where_the_speech_does():
    pcm = np.array([0, 0.001, 0.5, -0.4, 0.002, 0], np.float32)
    assert run.trim_silence(pcm).tolist() == [np.float32(0.5), np.float32(-0.4)]


def test_the_silence_a_player_hears_and_the_text_speed_beside_the_voice():
    # 1 s of sound at t=10, the next arrives 0.5 s after it ran out
    got = run.flow([(10.0, 1.0), (10.2, 1.0), (12.5, 1.0)], [9.0, 9.5, 10.5, 12.5])
    assert got == {
        "longest_gap": 500,
        "text_per_s_alone": 2.0,
        "text_per_s_voice": 0.5,
    }


def test_a_reply_to_half_a_question_is_not_the_answer():
    stop, audio = "input_audio_buffer.speech_stopped", run.AUDIO
    early = [(4.0, stop), (5.0, audio)]
    assert not run.answered(None, early, "completed")
    assert not run.answered(6.0, early, "completed")
    events = [*early, (6.5, stop), (7.0, audio)]
    assert run.answered(6.0, events, "completed")
    assert not run.answered(6.0, events, "cancelled")
