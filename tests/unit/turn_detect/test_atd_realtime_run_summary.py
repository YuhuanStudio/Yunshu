import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "research"))

import atd_realtime_run as run  # noqa: E402


def test_summary_measures_first_audio_after_each_stop():
    log = [
        (1.0, 1000, "input_audio_buffer.speech_started"),
        (2.0, 2000, "input_audio_buffer.speech_stopped"),
        (2.4, 2100, "response.audio.delta"),
        (5.0, 5000, "input_audio_buffer.speech_stopped"),
        (5.1, 5100, "response.audio.delta"),
    ]
    out = run.summarize(log, sent_end_wall=1.9)
    assert [t["first_audio_after_stop_ms"] for t in out["turns"]] == [400, 100]
    assert out["turns"][0]["first_audio_after_audio_end_ms"] == 500
    assert out["errors"] == [] and out["responses"] == 0


def test_summary_reports_a_stop_without_audio():
    out = run.summarize(
        [(1.0, 10, "input_audio_buffer.speech_stopped")], sent_end_wall=0.5
    )
    assert out["turns"][0]["first_audio_after_stop_ms"] is None


def test_pcm_load_resamples_to_24k(tmp_path):
    import wave

    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(2 * 16000))
    assert len(run.load_pcm24k(p)) == 2 * 24000


def test_summary_counts_the_ga_audio_delta_name():
    log = [
        (2.0, 2000, "input_audio_buffer.speech_stopped"),
        (2.3, 2000, "response.output_audio.delta"),
    ]
    out = run.summarize(log, sent_end_wall=1.0)
    assert out["turns"][0]["first_audio_after_stop_ms"] == 300
