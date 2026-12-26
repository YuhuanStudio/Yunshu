"""The Flash-Next MTP head on the fused HC / MoE kernels (``FlashNextHead._fused_steps``) at real size.

Needs the Flash-Next checkpoint (``YUNSHU_FNC_MODEL``, default the oQ2.5e-mtp one) and a Metal GPU; skipped
otherwise. Greedy streams of the same prompts: spec off, spec on with the upstream head layer, spec on
with the fused head solo and beside a second row. Streams are no longer bit-identical across spec on / off, head layers or
row counts (user decision 2026-12-05: the verify window size changes the target's arithmetic, and ``yunshu-verify quality``
judges the distribution), so this checks that every stream completes, the fused head engages and its draft acceptance is
not worse than half the upstream head's."""

from __future__ import annotations

import asyncio
import gc
import os
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.driver_layers import layer_for
from tests.support.fixed_host import fixed_host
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
    # SPEC-116: the runner's gate reads the host; this test is about the fused head, not the machine.
    # A module-scoped fixture takes no function-scoped monkeypatch, so it makes its own.
    with pytest.MonkeyPatch.context() as mp, fixed_host(mp):
        eng = Engine(str(MODEL), EngineConfig(prefill_step_size=512))
        asyncio.run(eng.start())
        lm_ref = weakref.ref(eng._model.language_model)
        yield eng
        asyncio.run(eng.stop())
    del eng
    gc.collect()
    if lm_ref() is not None:  # name what keeps the language model alive
        for r in gc.get_referrers(lm_ref()):
            print("LM-REFERRER", type(r).__name__, str(r)[:300], file=sys.stderr)
            for r2 in gc.get_referrers(r)[:4]:
                print("   <-", type(r2).__name__, str(r2)[:200], file=sys.stderr)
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


def _streams(engine, prompts, **kw):
    """Step the driver on the engine's MLX thread: the model's weights and its generation stream belong to that thread
    ('There is no Stream(gpu, N) in current thread' when stepped from the pytest thread)."""
    from yunshu_engine.mlx_executor import get_mlx_executor

    return get_mlx_executor().submit(_streams_here, engine, prompts, **kw).result()


def _streams_here(engine, prompts, *, spec, fused, monkeypatch):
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
    upstream, du = _streams(
        engine, prompts, spec=True, fused=False, monkeypatch=monkeypatch
    )
    both, d = _streams(engine, prompts, spec=True, fused=True, monkeypatch=monkeypatch)
    solo = [
        _streams(engine, [p], spec=True, fused=True, monkeypatch=monkeypatch)[0][0]
        for p in prompts
    ]
    assert all(len(s) == TOKENS for s in plain)
    assert all(len(s) == TOKENS for s in (*upstream, *both, *solo))
    assert d.drafted > 0 and du.drafted > 0
    # a fused head that drafts garbage would accept (almost) nothing; the upstream head's rate is the reference
    assert d.accepted / d.drafted >= 0.5 * du.accepted / du.drafted, (
        d.accepted,
        d.drafted,
        du.accepted,
        du.drafted,
    )
