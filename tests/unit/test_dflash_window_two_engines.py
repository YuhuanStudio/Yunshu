"""Two DFlash engines given the same tokens keep their own drafter windows.

The window store is one per process and its key named no model, so the engine that stored last handed its captured
states to the other: a shape mismatch when the drafters capture different layer counts, noise drafts otherwise.
Needs Qwen3.5-0.8B (the drafters are random, built here); skipped where it is absent.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.dflash_dir import write_dflash_drafter
from yunshu_engine.blocks import window_store
from yunshu_verify import paths

PROMPT = "Here is a list of fruit and where each one grows. " * 40


def test_the_key_follows_the_target_and_not_its_id():
    a, b = SimpleNamespace(), SimpleNamespace()
    salt = window_store.target_salt(a, [0, 3], 7)
    assert salt == window_store.target_salt(a, [0, 3], 7)
    assert salt != window_store.target_salt(b, [0, 3], 7)
    assert salt != window_store.target_salt(a, [0, 1, 3], 7)
    assert salt != window_store.target_salt(a, [0, 3], 8)
    # a checkpoint named by its fingerprint keeps its key across restarts
    a._yunshu_window_target = b._yunshu_window_target = "fingerprint"
    assert window_store.target_salt(a, [0], 0) == window_store.target_salt(b, [0], 0)


def test_an_unload_drops_only_its_own_windows():
    window_store.clear()
    window_store.set_budget(1 << 20)
    mine = window_store.key_for(1, [1], "a")
    other = window_store.key_for(2, [1], "b")
    window_store.put(mine, [], 1)
    window_store.put(other, [], 1)
    window_store.drop({"a"})
    assert list(window_store._STORE) == [other]
    window_store.clear()


def _model() -> Path | None:
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "Qwen3.5-0.8B-MLX-bf16"
    return model if list(model.glob("*.safetensors")) else None


@pytest.mark.skipif(_model() is None, reason="Qwen3.5-0.8B-MLX-bf16 is not installed")
def test_two_engines_with_the_same_prompt(
    tmp_path, monkeypatch, without_memory_admission
):
    from yunshu_engine.engine import Engine

    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "1")
    model = _model()
    two = write_dflash_drafter(model, tmp_path / "two")
    three = write_dflash_drafter(model, tmp_path / "three", layer_ids=[0, 1, 2])
    seeded: list[tuple[int, int]] = []
    hits: list = []

    async def start(drafter: Path) -> Engine:
        monkeypatch.setenv("YUNSHU_DRAFT", str(drafter))
        engine = Engine(str(model))
        await engine.start()
        dflash = engine._batch_runner.driver.dflash
        seed = dflash.seed

        def spy(row, layers):
            seeded.append((len(layers), len(dflash.capture_ids)))
            seed(row, layers)

        dflash.seed = spy
        return engine

    async def run() -> None:
        first, second = await start(two), await start(three)
        try:
            for engine, prompt in (
                (first, PROMPT),
                (second, PROMPT),
                (first, PROMPT),  # the same tokens again: a prefix hit that seeds
                (second, PROMPT),
            ):
                out = await engine.generate(prompt, max_tokens=8, temperature=0.0)
                assert out
                hits.append(out.get("cached_tokens", out.get("usage")))
        finally:
            await first.stop()
            await second.stop()

    window_store.clear()
    asyncio.run(run())
    assert seeded, f"no window was restored: {window_store.stats()} {hits}"
    assert all(got == want for got, want in seeded), seeded
