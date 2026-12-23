"""The arithmetic of scripts/research/tts_stream_check.py, and its flow with a stand-in engine."""

import asyncio
import importlib.util
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "tts_stream_check.py"
)
spec = importlib.util.spec_from_file_location("tts_stream_check", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_difference_of_two_decodes():
    a = np.array([1000.0, -1000.0, 1000.0])
    got = run.difference(a, np.array([1010.0, -1000.0, 1000.0, 5.0]))
    assert got == {"samples": [3, 4], "max_int16": 10, "snr_db": 44.8}


def test_one_utterance_is_timed_and_interrupted():
    class Engine:
        _executor = ThreadPoolExecutor(max_workers=1)

        async def synthesize_stream(self, text, cancel_event, **kw):
            yield {"audio": b"\0" * 44 + struct.pack("<h", 7)}
            if not cancel_event.is_set():
                yield {"audio": struct.pack("<h", 8)}

    row, audio = asyncio.run(run.say(Engine(), "x"))
    assert audio.tolist() == [7, 8] and "after_interrupt_ms" not in row
    row, audio = asyncio.run(run.say(Engine(), "x", cancel_after_first=True))
    assert audio.tolist() == [7] and "after_interrupt_ms" in row
