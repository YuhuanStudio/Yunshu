"""The Flash-Next MTP head on the fused HC / MoE kernels (``FlashNextHead._fused_steps``) at real size.

Needs the Flash-Next checkpoint (``YUNSHU_FNC_MODEL``, default the oQ2.5e-mtp one) and a Metal GPU; skipped
otherwise. Greedy streams of the same prompts: spec off, spec on with the upstream head layer, spec on
with the fused head solo and beside a second row. Speculation only decides how much a step commits, so all
streams must be equal."""

from __future__ import annotations

import asyncio
import gc
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for
from yunshu_verify import paths as host

mx = pytest.importorskip("mlx.core")

MODEL = Path(
    os.environ.get(
        "YUNSHU_FNC_MODEL",
        str(host.MODELS_SECONDARY / "Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp"),
    )
)
pytestmark = pytest.mark.skipif(
    not MODEL.exists() or mx.default_device() != mx.gpu,
    reason="real Flash-Next checkpoint and a Metal GPU required",
)
TOKENS = 40


@pytest.fixture(scope="module")
def engine():
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    eng = Engine(str(MODEL), EngineConfig(prefill_step_size=512))
    asyncio.run(eng.start())
    yield eng
    asyncio.run(eng.stop())
    del eng
    gc.collect()
    mx.clear_cache()
    held = mx.get_active_memory() / 2**30
    # HWV-4: a module-level MLP-block table kept the language model alive after stop(): 49 GiB for the rest of the suite
    assert held < 8.0, f"engine.stop() left {held:.1f} GiB of MLX memory active"


def _prompts():
    out = []
    for seed, n in ((1, 300), (2, 517)):
        mx.random.seed(seed)
        out.append(mx.random.randint(1000, 20000, (n,)).tolist())
    return out


def _streams(engine, prompts, *, spec, fused, monkeypatch):
    from yunshu_engine.arch.qwen4 import flashnext
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    lm = engine._model.language_model
    drafter = engine._batch_runner.drafter if spec else None
    with monkeypatch.context() as m:
        if spec:
            real = flashnext.FlashNextHead._fused_ok
            m.setattr(
                flashnext.FlashNextHead,
                "_fused_ok",
                lambda self: bool(fused and real(self)),
            )
        driver = RoundDriver(
            SimpleNamespace(language_model=lm),
            layer=layer_for(SimpleNamespace(language_model=lm)),
            drafter=drafter,
            plain_verify=not spec,
            stop_tokens=set(),
        )
        out = {i: [] for i in range(len(prompts))}
        for i, ids in enumerate(prompts):
            driver.add(Request(ids, TOKENS, handle=i))
        for _ in range(2000):
            if not driver.busy():
                break
            for e in driver.step():
                if e.token is not None:
                    out[e.handle].append(int(e.token))
        assert not driver.busy()
    return [out[i] for i in range(len(prompts))], driver


def test_fused_head_engages(engine, monkeypatch):
    from yunshu_engine.arch.qwen4 import flashnext

    _, driver = _streams(
        engine, _prompts()[:1], spec=True, fused=True, monkeypatch=monkeypatch
    )
    assert isinstance(driver.head, flashnext.FlashNextHead)
    assert driver.head._fused_ok()


def test_fused_head_keeps_every_rows_tokens(engine, monkeypatch):
    prompts = _prompts()
    plain, _ = _streams(
        engine, prompts, spec=False, fused=False, monkeypatch=monkeypatch
    )
    upstream, _ = _streams(
        engine, prompts, spec=True, fused=False, monkeypatch=monkeypatch
    )
    both, d = _streams(engine, prompts, spec=True, fused=True, monkeypatch=monkeypatch)
    solo = [
        _streams(engine, [p], spec=True, fused=True, monkeypatch=monkeypatch)[0][0]
        for p in prompts
    ]
    assert all(len(s) == TOKENS for s in plain)
    assert upstream == plain
    assert both == plain
    assert solo == plain
    assert d.drafted > 0
