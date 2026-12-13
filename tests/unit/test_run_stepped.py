"""run_stepped: a generator whose yields are pause points becomes one engine task per advance (fairness with decode
rounds); same result, cancel and disconnect stop between steps and close the generator."""

from __future__ import annotations

import asyncio
import threading

import numpy as np
import pytest

from yunshu_engine.engine_work import run_stepped


class _Eng:
    def __init__(self):
        self.tasks = 0

    async def run_on_mlx(self, fn, *args, workspace=0):
        self.tasks += 1
        await asyncio.sleep(0)  # a decode round can run here
        return fn(*args)


def _make(log):
    def gen():
        try:
            for i in range(5):
                log.append(i)
                yield
            return "done"
        finally:
            log.append("closed")

    return gen


def test_off_is_one_task_same_result():
    e, log = _Eng(), []
    assert asyncio.run(run_stepped(e, _make(log), slice_ms=0)) == "done"
    assert e.tasks == 1 and log == [0, 1, 2, 3, 4, "closed"]


def test_sliced_is_one_task_per_step_same_result():
    e, log = _Eng(), []
    assert asyncio.run(run_stepped(e, _make(log), slice_ms=40)) == "done"
    assert e.tasks == 1 + 6 and log == [0, 1, 2, 3, 4, "closed"]


def test_cancel_event_stops_between_steps_and_closes():
    e, log = _Eng(), []
    ev = threading.Event()
    orig = e.run_on_mlx

    async def run(fn, *a, workspace=0):
        out = await orig(fn, *a)
        if len(log) == 2:
            ev.set()  # the client hangs up after step 2
        return out

    e.run_on_mlx = run
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_stepped(e, _make(log), slice_ms=40, cancel_event=ev))
    assert log[-1] == "closed" and len([x for x in log if x != "closed"]) < 5


def test_task_cancel_closes_generator():
    class Slow(_Eng):
        async def run_on_mlx(self, fn, *args, workspace=0):
            await asyncio.sleep(0.02)
            return fn(*args)

    e, log = Slow(), []

    async def go():
        t = asyncio.create_task(run_stepped(e, _make(log), slice_ms=40))
        await asyncio.sleep(0.05)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

    asyncio.run(go())
    assert log[-1] == "closed" and len(log) < 6


def test_error_in_a_step_propagates():
    def gen():
        yield
        raise ValueError("boom")

    with pytest.raises(ValueError):
        asyncio.run(run_stepped(_Eng(), gen, slice_ms=40))


def test_tts_synthesize_sliced_equals_unsliced(monkeypatch):
    from unittest.mock import MagicMock

    from yunshu_engine.tts_engine import TTSEngine

    def run(slice_ms):
        monkeypatch.setenv("YUNSHU_AUX_SLICE_MS", str(slice_ms))
        eng = TTSEngine("kokoro-test")
        m = MagicMock()
        chunks = [np.linspace(-0.5, 0.5, 800 + 100 * i) for i in range(3)]

        def _generate(text, verbose=False):
            for c in chunks:
                r = MagicMock()
                r.audio = c
                yield r

        m.generate = _generate
        m.sample_rate = 16000
        eng._model = m
        eng.run_on_mlx = _Eng().run_on_mlx if slice_ms else None
        return asyncio.run(eng.synthesize("hello"))

    assert run(0) == run(40)


def test_image_denoise_steps_yield_once_per_step_and_match_denoise():
    from yunshu_engine.image_engine import ImageGenEngine

    eng = ImageGenEngine.__new__(ImageGenEngine)

    def step(row):
        row.latents = row.latents + 1
        row.step += 1

    eng._step = step
    g = eng._denoise_steps(10, [0] * 9, None, 4)
    n = 0
    try:
        while True:
            next(g)
            n += 1
    except StopIteration as stop:
        assert stop.value == 14
    assert n == 4
    assert eng._denoise(10, [0] * 9, None, 4) == 14


@pytest.mark.parametrize(
    "name", ["_img2img_steps", "_inpaint_steps", "_controlnet_steps"]
)
def test_every_image_pipeline_is_a_step_generator(name):
    import inspect

    from yunshu_engine.image_engine import ImageGenEngine

    assert inspect.isgeneratorfunction(getattr(ImageGenEngine, name))
    assert not inspect.isgeneratorfunction(
        getattr(
            ImageGenEngine,
            name.replace("_steps", "_pipeline")
            .replace("_controlnet_pipeline", "_run_real_controlnet")
            .replace("_img2img_pipeline", "_run_img2img_pipeline")
            .replace("_inpaint_pipeline", "_run_inpaint_pipeline"),
        )
    )
