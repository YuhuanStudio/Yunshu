"""MS-092: a client that never reads the image stream cannot pin the shared executor thread:
the producer drops previews instead of waiting, finishes, and another request runs."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from yunshu_engine.image_engine import ImageGenEngine


@pytest.mark.asyncio
@pytest.mark.usefixtures("without_memory_admission")
async def test_never_reading_client_does_not_hold_the_executor(monkeypatch):
    eng = ImageGenEngine("/m/z-image-turbo")
    eng._executor = ThreadPoolExecutor(max_workers=1)
    eng._model = object()
    steps = 100  # more events than the 64-slot queue holds
    produced = threading.Event()
    ran_between_steps = []
    monkeypatch.setattr(eng, "_preview", lambda *a: b"png")

    def fake_steps(on_step, **kw):
        for t in range(steps):
            on_step(t, None)
            if t == 1:  # another request arrives during the second step
                eng._executor.submit(lambda: ran_between_steps.append(t))
            yield
        assert ran_between_steps, "no other work ran between two denoise steps"
        produced.set()
        return b"png"

    monkeypatch.setattr(eng, "_parts", fake_steps)

    agen = eng.generate_image_stream(
        "a cat", num_inference_steps=100, width=64, height=64, preview_interval=1
    )
    await agen.__anext__()  # first frame, then the client stops reading
    t0 = time.monotonic()
    assert await asyncio.get_running_loop().run_in_executor(None, produced.wait, 4.0)
    done = eng._executor.submit(lambda: 1)  # another request wants the thread
    assert await asyncio.wait_for(asyncio.wrap_future(done), 4.0) == 1
    assert time.monotonic() - t0 < 4.0
    await agen.aclose()
    eng._executor.shutdown(wait=True)
