import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "unload_spoken", Path(__file__).parents[2] / "scripts/research/unload_spoken.py"
)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_one_load_answers_text_then_speech_then_a_speech_that_is_left():
    got = script.requests("m")
    assert [n for n, _ in got] == ["text", "spoken", "cancelled"]
    text, spoken, cancelled = (b for _, b in got)
    assert "modalities" not in text and spoken["modalities"] == ["text", "audio"]
    assert cancelled["stream"] and not spoken.get("stream")
