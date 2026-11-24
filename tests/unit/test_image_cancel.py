"""Image cancel: a client disconnect stops the diffusion.

generate() once swallowed cancel_event, so /images/variations and /images/edits ran the full img2img
diffusion after a disconnect; the sweep missed controlnet / inpaint. The sync pipelines are replaced by a
closure that polls the cancel flag it is handed the way a denoise step does (no MLX): the engine must hand it
a flag that turns true when the caller's cancel_event is set, early or while it runs, for every entry point.
The per-step check inside the real denoise loop needs a GPU and stays a source test below."""

from __future__ import annotations

import asyncio
import inspect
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

    monkeypatch.setattr(eng, pipeline_name, pipeline)
    monkeypatch.setattr(eng, "_apply_inline_loras", lambda tags: None)
    return eng, seen


CALLS = {
    "variation": (
        "_run_img2img_pipeline",
        lambda eng, ev: eng.generate(image=b"x", cancel_event=ev),
    ),
    "controlnet": (
        "_run_real_controlnet",
        lambda eng, ev: eng.generate_controlled_image("p", b"x", cancel_event=ev),
    ),
    "inpaint": (
        "_run_inpaint_pipeline",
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
    assert "ran_to_completion" not in seen, f"{name} ran the whole diffusion after the disconnect"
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
    eng, seen = _engine(monkeypatch, "_run_img2img_pipeline")
    monkeypatch.setattr(eng, "_run_img2img_pipeline", lambda *a, **kw: b"png")
    out = asyncio.run(eng.generate(image=b"x"))
    assert out == [b"png"]


def test_img2img_pipeline_checks_cancel_flag_per_step():
    src = inspect.getsource(ImageGenEngine._run_img2img_pipeline)
    assert "cancel_flag=None" in src
    # the per-step check lives in the one shared denoise loop, which this pipeline calls
    # with its flag and start step
    assert "cancel_flag=cancel_flag" in src and "start_step=start_step" in src
    loop = inspect.getsource(ImageGenEngine._denoise)
    i = loop.index("for t in range(start_step, num_steps):")
    j = loop.index("self._transformer(", i)
    assert "cancel_flag.is_set()" in loop[i:j]
