"""An unseeded generate_image call draws a fresh seed (it used a hardcoded 42: the MCP generate_image tool returned
the same picture for every prompt-identical call); an explicit seed, 0 included, is kept."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from yunshu_engine.image_engine import ImageGenEngine


def _engine(seen):
    eng = ImageGenEngine.__new__(ImageGenEngine)
    eng._transformer = object()
    eng._running = True
    eng._executor = ThreadPoolExecutor(max_workers=1)

    def pipeline_steps(**kw):
        seen.append(kw["seed"])
        yield
        return b"png"

    eng._pipeline_steps = pipeline_steps
    eng._apply_inline_loras = lambda tags: False
    return eng


@pytest.mark.usefixtures("without_memory_admission")
def test_unseeded_calls_differ_and_explicit_seeds_are_kept():
    seen: list[int] = []
    eng = _engine(seen)

    async def go():
        for seed in (None, None, 0, 7):
            await eng.generate_image("a cat", width=64, height=64, seed=seed)

    asyncio.run(go())
    assert seen[0] != seen[1] and seen[0] != 42 and seen[2:] == [0, 7]
