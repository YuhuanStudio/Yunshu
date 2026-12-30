import importlib.util
import io
import wave
from array import array
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "check_spoken_answer",
    Path(__file__).parents[2] / "scripts/realmodel/check_spoken_answer.py",
)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_the_other_recording_has_the_same_length_and_other_samples():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(array("h", range(100)).tobytes())
    got = script.same_length_other(buf.getvalue())
    with wave.open(io.BytesIO(got)) as wav:
        samples = array("h", wav.readframes(wav.getnframes()))
    assert len(got) == len(buf.getvalue()) and list(samples) == list(range(99, -1, -1))


def test_a_report_keeps_what_failed_and_drops_the_sound(tmp_path):
    report = script.Report(tmp_path / "r.json")
    report.note("a", True, sound="x" * 10)
    report.note("b", False)
    report.note("c")
    assert report.failed == ["b"] and "sound" not in (tmp_path / "r.json").read_text()


def test_an_answer_must_say_every_expected_word():
    answer = {"status": 200, "text": "It is 52 on Green."}
    assert script.says(answer, "52", "green") and not script.says(answer, "31")
    assert not script.says(answer | {"status": 400}, "52")


@pytest.mark.parametrize(
    "argv", [["--part", "hearing"], ["--part", "beside"], ["--part", "nothing"]]
)
def test_a_part_without_what_it_needs_stops_before_a_server(tmp_path, argv):
    with pytest.raises(SystemExit):
        script.main(["--model", str(tmp_path), "--out", str(tmp_path), *argv])
