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
    eng = ImageGenEngine.__new__(ImageGenEngine)
    eng._executor = ThreadPoolExecutor(max_workers=1)
    eng._diffusion_scheduler_type = None
    eng._transformer = object()
    steps = 500  # far more previews than the 64-slot queue holds
    produced = threading.Event()

    monkeypatch.setattr(eng, "_apply_inline_loras", lambda tags: False)
    monkeypatch.setattr(eng, "_encode_prompt", lambda p: None)
    monkeypatch.setattr(eng, "_resolve_sigmas", lambda *a, **k: None)
    monkeypatch.setattr(eng, "_decode_latents", lambda *a, **k: None)
    monkeypatch.setattr(eng, "_to_png", lambda img: b"png")
    monkeypatch.setattr(eng, "_finish", lambda *a, **k: b"png")

    ran_between_steps = []

    def fake_denoise(latents, sigmas, cap, n, cancel_flag=None, on_step=None, **kw):
        for t in range(n):
            on_step(latents, t)
            if t == 1:  # another request arrives during the second step
                eng._executor.submit(lambda: ran_between_steps.append(t))
            yield
        assert ran_between_steps, "no other work ran between two denoise steps"
        produced.set()
        return latents

    monkeypatch.setattr(eng, "_denoise_steps", fake_denoise)
    import mlx.core as mx

    monkeypatch.setattr(mx, "eval", lambda *a, **k: None)
    monkeypatch.setattr(mx.random, "normal", lambda **k: mx.zeros((1,)))

    agen = eng.generate_image_stream(
        "a cat", num_inference_steps=steps, width=64, height=64
    )
    await agen.__anext__()  # first frame, then the client stops reading
    t0 = time.monotonic()
    assert await asyncio.get_running_loop().run_in_executor(None, produced.wait, 4.0)
    done = eng._executor.submit(lambda: 1)  # another request wants the thread
    assert await asyncio.wait_for(asyncio.wrap_future(done), 4.0) == 1
    assert time.monotonic() - t0 < 4.0
    await agen.aclose()
    eng._executor.shutdown(wait=True)
