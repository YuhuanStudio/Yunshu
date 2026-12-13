"""Image cancel: a client disconnect stops the diffusion.

generate() once swallowed cancel_event, so /images/variations and /images/edits ran the full img2img
diffusion after a disconnect; the sweep missed controlnet / inpaint. The sync pipelines are replaced by a
closure that polls the cancel flag it is handed the way a denoise step does (no MLX): the engine must hand it
a flag that turns true when the caller's cancel_event is set, early or while it runs, for every entry point.
The per-step check inside the denoise loop is in test_image_pipeline_behaviour.py and test_image_denoise_loop.py."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from yunshu_engine.image_engine import ImageGenEngine


def _engine(monkeypatch, pipeline_name):
    eng = ImageGenEngine("/models/test-image")
    eng._transformer = object()  # "loaded"
    seen = {}

    def pipeline(*a, **kw):
        flag = kw["cancel_flag"]
        seen["flag"] = flag
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if flag.is_set():
                seen["stopped_after"] = time.monotonic() - seen["t0"]
                raise asyncio.CancelledError()
            time.sleep(0.01)
        seen["ran_to_completion"] = True
        return b"png"
        yield  # a generator: the engine runs it one advance per task

    monkeypatch.setattr(eng, pipeline_name, pipeline)
    monkeypatch.setattr(eng, "_apply_inline_loras", lambda tags: None)
    return eng, seen


CALLS = {
    "variation": (
        "_img2img_steps",
        lambda eng, ev: eng.generate(image=b"x", cancel_event=ev),
    ),
    "controlnet": (
        "_controlnet_steps",
        lambda eng, ev: eng.generate_controlled_image("p", b"x", cancel_event=ev),
    ),
    "inpaint": (
        "_inpaint_steps",
        lambda eng, ev: eng.inpaint("p", b"x", mask=b"m", cancel_event=ev),
    ),
}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_disconnect_mid_diffusion_reaches_the_pipeline_flag(monkeypatch, name):
    pipeline, call = CALLS[name]
    eng, seen = _engine(monkeypatch, pipeline)
    cancel = threading.Event()

    async def main():
        seen["t0"] = time.monotonic()
        task = asyncio.ensure_future(call(eng, cancel))
        await asyncio.sleep(0.2)
        cancel.set()  # the late disconnect
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 4)

    asyncio.run(main())
    assert "ran_to_completion" not in seen, (
        f"{name} ran the whole diffusion after the disconnect"
    )
    assert seen["stopped_after"] < 2


@pytest.mark.parametrize("name", sorted(CALLS))
def test_already_cancelled_request_starts_cancelled(monkeypatch, name):
    pipeline, call = CALLS[name]
    eng, seen = _engine(monkeypatch, pipeline)
    cancel = threading.Event()
    cancel.set()

    async def main():
        seen["t0"] = time.monotonic()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(call(eng, cancel), 4)

    asyncio.run(main())
    assert "ran_to_completion" not in seen


def test_without_a_cancel_event_the_pipeline_runs_to_the_end(monkeypatch):
    eng, seen = _engine(monkeypatch, "_img2img_steps")

    def steps(*a, **kw):
        return b"png"
        yield

    monkeypatch.setattr(eng, "_img2img_steps", steps)
    out = asyncio.run(eng.generate(image=b"x"))
    assert out == [b"png"]
