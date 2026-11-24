"""/v1/audio/speech ran the ffmpeg transcode (a blocking subprocess, up to 30 s) on the event loop."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from yunshu_gateway.routers import audio


@pytest.mark.asyncio
async def test_transcode_runs_off_the_event_loop(monkeypatch):
    loop_thread = threading.get_ident()
    seen = {}

    def slow(wav, fmt):
        seen["thread"] = threading.get_ident()
        time.sleep(0.3)
        return b"x", "audio/mpeg", True

    monkeypatch.setattr(audio, "_transcode_wav", slow)
    ticks = []

    async def ticker():
        while True:
            ticks.append(1)
            await asyncio.sleep(0.02)

    t = asyncio.ensure_future(ticker())
    out = await audio._transcode_wav_off_loop(b"w", "mp3")
    t.cancel()
    assert out == (b"x", "audio/mpeg", True)
    assert seen["thread"] != loop_thread
    assert len(ticks) >= 5  # the loop kept running while ffmpeg "worked"
