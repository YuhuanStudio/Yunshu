"""A request's LoRA is wrapped into the shared transformer for its whole picture: another picture must not run
between two of its steps (H47 A: a plain picture ran 5 of 6 steps with a streamed request's LoRA)."""

from __future__ import annotations

import asyncio

import pytest

from yunshu_engine.image_engine import ImageGenEngine

STEPS = 6


def _engine():
    eng = ImageGenEngine("/models/test-image")
    eng._transformer = object()
    lora: list[str] = []
    seen: list[tuple[str, tuple[str, ...]]] = []

    def apply(tags):
        lora.extend(name for name, _ in tags)
        return bool(tags)

    def steps(prompt, on_step=None, **kw):
        for _ in range(STEPS):
            seen.append((prompt.strip(), tuple(lora)))
            yield
        return b"png"

    eng._apply_inline_loras = apply
    eng.unload_diffusion_lora = lora.clear
    eng._pipeline_steps = steps
    return eng, seen


@pytest.mark.usefixtures("without_memory_admission")
@pytest.mark.parametrize("streamed", [True, False])
def test_another_pictures_lora_never_gets_into_a_picture(streamed):
    eng, seen = _engine()

    async def with_lora():
        if not streamed:
            await eng.generate_image("styled <lora:style:1.0>", width=64, height=64)
            return
        async for _ in eng.generate_image_stream(
            "styled <lora:style:1.0>", width=64, height=64
        ):
            pass

    async def both():
        await asyncio.gather(
            with_lora(), eng.generate_image("plain", width=64, height=64)
        )

    asyncio.run(both())
    assert [used for name, used in seen if name == "plain"] == [()] * STEPS
    assert [used for name, used in seen if name == "styled"] == [("style",)] * STEPS


@pytest.mark.usefixtures("without_memory_admission")
def test_a_stream_whose_client_left_lets_the_next_picture_run():
    eng, _ = _engine()

    async def run():
        stream = eng.generate_image_stream(
            "a", width=64, height=64, num_inference_steps=STEPS, preview_interval=0
        )

        async def one():
            async for _ in stream:
                break
            await stream.aclose()

        eng._pipeline_steps = lambda prompt, on_step=None, **kw: _forever(on_step)
        first = asyncio.ensure_future(one())
        await asyncio.wait_for(first, 5)
        eng._pipeline_steps = _engine()[0]._pipeline_steps
        assert await asyncio.wait_for(eng.generate_image("b", width=64, height=64), 5)

    def _forever(on_step):
        t = 0
        while True:
            on_step(None, t)
            t += 1
            yield

    asyncio.run(run())
