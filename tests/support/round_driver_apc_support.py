"""Shared helpers of test_round_driver_apc.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import pytest

from tests.support.driver_layers import layer_for
from tests.support.round_driver_support import N, _tiny

mx = pytest.importorskip("mlx.core")


@pytest.fixture(scope="module")
def tiny():
    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs M5-class tensor ops")
    return _tiny()


def _manager():
    from mlx_vlm.apc import APCManager

    mgr = APCManager(
        num_blocks=64,
        block_size=16,
        overrides={
            "memory_max_gb": 1,
            "checkpoint_entries": 4,
            "checkpoint_interval_tokens": 256,
        },
    )
    # D16 (like D12): admission asks the HOST how much memory is free; on a helper running twelve xdist workers the checkpoint store was refused, the lookup found nothing (hit 0) and
    # test_c_qwen35_apc_hit_equals_cold failed once in the full suite. These tests are about hit == cold, not about the host's memory.
    mgr._memory_headroom = lambda: 64 << 30
    return mgr


def _run(lm, drafter, prompts, apc=None, chunk=128, sampled=False):
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    d = RoundDriver(
        lm,
        layer=layer_for(lm),
        drafter=drafter,
        stop_tokens=set(),
        chunk=chunk,
        apc=apc,
    )
    outs, hits = [], []
    for i, p in enumerate(prompts):
        sampling = None
        if sampled:
            from types import SimpleNamespace

            sampling = SimpleNamespace(
                temperature=0.0001,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                xtc_probability=0.0,
                xtc_threshold=0.0,
                xtc_special_tokens=None,
                seed=1,
            )
        hits.append(d.add(Request(p, N, handle=i, sampling=sampling)))
        out = []
        while d.busy():
            out += [e.token for e in d.step()]
        outs.append(out)
    return outs, hits, d


def a_prompt_without_media_tokens_skips_the_media_scans(tiny, monkeypatch):
    """Every media check walks all prompt ids in Python (several times per lookup at 32K); a text prompt
    needs none of them, so the lookup must not call them, and the hit still equals the cold run."""
    import mlx_vlm.apc as apc_mod

    lm, _ = tiny
    prompt = [(7 * i + 11) % 500 for i in range(600)]
    cold, _, _ = _run(lm, None, [prompt])
    apc = _manager()
    first, _, d = _run(lm, None, [prompt], apc=apc)
    d.flush_checkpoints()
    # a tiny-model driver has no media ids: give it some that the prompt never contains
    d._media_ids = {900, 901}
    calls = []
    real = apc_mod.media_token_spans
    monkeypatch.setattr(
        apc_mod,
        "media_token_spans",
        # only walks over a non-empty media set cost anything (an empty set returns at once)
        lambda *a, **k: (calls.append(1) if set(a[1]) else None) or real(*a, **k),
    )
    from yunshu_engine.round_driver.driver import Request

    hit = d.add(Request(prompt, N, handle=7))
    out = []
    while d.busy():
        out += [e.token for e in d.step()]
    assert hit > 0, (
        f"no checkpoint was restored (hit {hit}): the store was refused, not an identity break"
    )
    assert out == cold[0] == first[0], (hit, out, cold[0], first[0])
    assert calls == []
