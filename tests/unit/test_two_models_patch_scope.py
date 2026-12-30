"""A model's kernels change nothing for another model of the process: two Flash-Next or Qwen4 rows side by side answer
the same after a Qwen3.5 model has loaded as before (its verify routing once replaced helpers every model shares)."""

import asyncio
import os
from pathlib import Path

import pytest

from tests.support.fixed_host import fixed_host
from yunshu_verify import paths

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

A = [{"role": "user", "content": "alpha beta gamma. " * 6}]
B = [{"role": "user", "content": "delta epsilon zeta eta theta. " * 14}]


def _model(name):
    model = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY)) / "tiny" / name
    if not (model / "config.json").is_file():
        pytest.skip(f"tiny/{name} is not installed")
    return str(model)


async def _ask(engine, messages):
    got = await engine.generate(
        messages=messages,
        max_tokens=32,
        temperature=0.0,
        enable_thinking=False,
        ignore_eos=True,
        logprobs=True,
    )
    entries = got["logprobs"]
    entries = entries.get("content", []) if isinstance(entries, dict) else entries
    return [(e.get("token_id"), e["logprob"]) for e in entries]


async def _beside(engine):
    return list(await asyncio.gather(_ask(engine, A), _ask(engine, B)))


@pytest.mark.parametrize("other", ["flashnext", "qwen4_moe"])
def test_loading_a_qwen35_model_does_not_change_another_models_rows(other, monkeypatch):
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver.driver import RoundDriver

    paths_ = _model(other), _model("qwen35")
    pick = RoundDriver._depths

    def one(driver, ready):  # one draft a round: the clock does not pick the window
        pick(driver, ready)
        return [max(0, min(1, r.req.max_tokens - r.generated - 1)) for r in ready]

    monkeypatch.setattr(RoundDriver, "_depths", one)
    monkeypatch.setenv("YUNSHU_APC_MEMORY_GB", "0")
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    monkeypatch.setenv("YUNSHU_SPEC_COPY_ROWS", "0")

    async def go():
        engine = Engine(paths_[0])
        await engine.start()
        try:
            await _ask(engine, B)  # a process's first reply can differ (B-528)
            before = await _beside(engine)
            qwen = Engine(paths_[1])
            await qwen.start()
            try:
                await _beside(qwen)
                loaded = await _beside(engine)
            finally:
                await qwen.stop()
            return before, loaded, await _beside(engine)
        finally:
            await engine.stop()

    with fixed_host(monkeypatch):
        before, loaded, after = asyncio.run(go())
    assert loaded == before, "a loaded Qwen3.5 model changed this model's rows"
    assert after == before, "a stopped Qwen3.5 model left this model's rows changed"


def test_the_shared_projection_helpers_stay_upstreams_own():
    from mlx_vlm.speculative.ops import linear

    from yunshu_engine.kernels.omlx import verify_linear

    names = (
        "_target_verify_linears",
        "_use_target_verify_dense",
        "_target_verify_linear",
    )
    stock = [getattr(linear, n) for n in names]
    import mlx.nn as nn

    from yunshu_engine.kernels.model_bindings import prepare

    verify_linear.apply(prepare(nn.Module()))
    try:
        assert [getattr(linear, n) for n in names] == stock
    finally:
        verify_linear.uninstall()
