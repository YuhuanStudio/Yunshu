"""The scoring and parsing of scripts/research/drama3_run.py, without a server."""

import importlib.util
import io
import wave
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "scripts" / "research" / "drama3_run.py"
spec = importlib.util.spec_from_file_location("drama3_run", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_cer_ignores_punctuation_case_and_cues():
    assert run.cer("Hello, world!", "hello world") == 0
    assert run.cer("[whispers] 明天出发。", "明天出发") == 0
    assert run.cer("abcd", "abxd") == 0.25
    assert run.cer("abcd", "") == 1.0
    assert run.cer("", "noise") == 1.0


def test_wav_and_sse():
    with wave.open(io.BytesIO(run.wav_bytes(b"\x00\x00" * 24, 24000))) as w:
        assert (w.getframerate(), w.getnframes()) == (24000, 24)
    lines = ["", 'data: {"type": "done"}', "data: [DONE]"]
    assert list(run.sse_events(lines)) == [{"type": "done"}]
