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

    row, chunks = asyncio.run(run.say(Engine(), "x"))
    assert run.pcm(chunks).tolist() == [7, 8] and "after_interrupt_ms" not in row
    row, chunks = asyncio.run(run.say(Engine(), "x", cancel_after_first=True))
    assert run.pcm(chunks).tolist() == [7] and "after_interrupt_ms" in row


def test_a_click_at_a_border_stands_above_the_jumps_inside():
    def chunk(*samples):
        return struct.pack(f"<{len(samples)}h", *samples)

    got = run.borders([b"\0" * 44 + chunk(0, 10, 20), chunk(900, 910)])
    assert got == {"chunks": 2, "border_jump": 880, "inside_jump": 10}


def test_the_orpheus_verdict():
    def row(border, inside, lengths):
        return {
            "borders": {"border_jump": border, "inside_jump": inside},
            "difference": {"samples": lengths},
        }

    ok = run.seamless([row(5, 90, [1000, 1030]), row(80, 20, [1000, 1000])])
    assert ok["on_by_default"] and ok["length_differs_pct"] == 1.5
    assert not run.seamless([row(95, 90, [1000, 1000])])["on_by_default"]
    assert not run.seamless([row(5, 90, [1000, 1100])])["on_by_default"]
