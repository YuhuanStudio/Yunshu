"""H3's MP4 is encoded on a worker thread, and a cancelled request leaves no file (B-082 M23)."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from yunshu_engine.h3 import engine  # noqa: E402


def _out():
    return {
        "video": np.zeros((1, 3, 2, 4, 4), dtype=np.float32),
        "audio": None,
        "rate": 8,
    }


def test_encoding_runs_beside_the_loop_and_counts_frames(monkeypatch, tmp_path):
    seen = {}

    def mux(path, frames, audio, **kw):
        seen["thread"] = threading.current_thread()
        Path(path).write_bytes(b"mp4")

    monkeypatch.setattr(engine, "mux_mp4", mux)
    monkeypatch.setattr(engine, "to_uint8_frames", lambda v: v[0].swapaxes(0, 1))
    n = asyncio.run(engine._write_mp4(str(tmp_path / "v.mp4"), _out()))
    assert n == 2 and seen["thread"] is not threading.main_thread()


def test_a_cancelled_request_leaves_no_file(monkeypatch, tmp_path):
    def mux(path, frames, audio, **kw):
        time.sleep(0.2)
        Path(path).write_bytes(b"mp4")

    monkeypatch.setattr(engine, "mux_mp4", mux)
    monkeypatch.setattr(engine, "to_uint8_frames", lambda v: v)
    path = tmp_path / "v.mp4"

    async def run():
        task = asyncio.ensure_future(engine._write_mp4(str(path), _out()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.4)

    asyncio.run(run())
    assert not path.exists()
