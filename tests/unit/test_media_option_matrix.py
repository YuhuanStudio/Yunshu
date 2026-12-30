"""B-416: media features and request options share the target verifier on tiny CPU models."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from tests.support.driver_layers import layer, layer_for
from tests.support.mask_guide import MaskGuide
from tests.support.round_driver_flashnext_dflash_support import make_dflash
from tests.support.round_driver_flashnext_support import _media_request, make_tiny
from tests.support.round_driver_generic_support import (
    TinyLM,
    _ForcedGuide,
    prompt,
    prompt_kwargs,
)
from yunshu_engine import settings
from yunshu_engine.batch_runner import (
    GeneratedTokenPenalty,
    LogitBiasProcessor,
    RowParams,
    RunStats,
)
from yunshu_engine.round_driver.driver import Request, RoundDriver


@pytest.fixture(autouse=True)
def cpu_bitmask(monkeypatch):
    """llguidance only ships a Metal bitmask kernel; use its bit definition on the CPU."""
    if mx.default_device() != mx.cpu:
        return

    def reference(logits, mask):
        words = mx.array(np.asarray(mask).view(np.uint32))
        ids = mx.arange(logits.shape[-1], dtype=mx.uint32)
        bits = (words[..., ids // 32] >> (ids % 32)) & 1
        return mx.where(bits != 0, logits, -mx.inf)

    monkeypatch.setattr("llguidance.mlx.apply_token_bitmask", reference)

    def unavailable(*a, **kw):
        def run(*a, **kw):
            raise RuntimeError("Metal is unavailable on this CPU-only option matrix")

        return run

    # Optional Metal optimizations catch an ordinary unavailable-device error
    # and run their CPU op graphs. A pytest skip would abort before that fallback.
    monkeypatch.setattr(mx.fast, "metal_kernel", unavailable)


@pytest.mark.parametrize("backend", ["copy", "head", "tree"])
@pytest.mark.parametrize("constraint", ["none", "mask", "forced"])
def test_media_options_apply_and_speculation_engages_or_names_its_refusal(
    monkeypatch, backend, constraint
):
    if backend == "copy":
        lm, head = TinyLM(seed=17), None
        model, target = lm, layer("generic", lm)
    else:
        lm, head = make_tiny()
        model = SimpleNamespace(language_model=lm)
        target = layer_for(model)
    tree, restore = make_dflash(lm) if backend == "tree" else (None, lambda: None)
    ids, count = prompt(18), 12
    original = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda key, *a, **kw: (
            True if key == "YUNSHU_JUMP_FORWARD" else original(key, *a, **kw)
        ),
    )

    def run(drafting):
        stats = RunStats()
        handle = SimpleNamespace(stats=stats)
        guide = (
            MaskGuide(64)
            if constraint == "mask"
            else _ForcedGuide(list(range(7, 7 + count)))
            if constraint == "forced"
            else None
        )
        processors = [LogitBiasProcessor({3: 0.4}), GeneratedTokenPenalty(0.1, 0.2)]
        sampling = RowParams(temperature=0.8, top_p=0.95, top_k=8, min_p=0.0, seed=191)
        if backend == "copy":
            # Stand in for the image encoder's replacement embeddings. They differ
            # from text embeddings and are consumed by the real generic forward.
            features = prompt_kwargs(lm, ids)
            features["inputs_embeds"] = features["inputs_embeds"] + 0.125
            req = Request(ids, count, prompt_kwargs=features)
        else:
            req = _media_request(lm, ids, shift=5, max_tokens=count)
            req.embeds = req.embeds + 0.125
        req.handle, req.guide, req.processors = handle, guide, processors
        req.sampling, req.logprobs, req.top_logprobs = sampling, True, 3
        req.draft = drafting and backend != "copy"
        req.ngram = drafting and backend == "copy"
        driver = RoundDriver(
            model,
            layer=target,
            drafter=head if backend == "head" else None,
            dflash_drafter=tree,
            plain_verify=backend != "copy" and not drafting,
            stop_tokens=set(),
            chunk=8,
            max_draft=1,
        )
        driver.add(req)
        keyed = driver.rows[0].keyed is not None
        events = []
        for _ in range(200):
            if not driver.busy():
                break
            events.extend(driver.step())
        assert not driver.busy()
        assert len(events) == count and all(e.fault is None for e in events)
        assert all(e.logprob is not None for e in events)
        tokens = [e.token for e in events]
        if constraint == "mask":
            assert all(MaskGuide.allowed(t, i) for i, t in enumerate(tokens))
        if constraint == "forced":
            assert tokens == list(range(7, 7 + count))
            if keyed:
                assert driver.steps < count  # jump-forward actually ran
            else:
                assert "jump_forward" in " ".join(stats.spec_details)
        if drafting:
            if backend == "copy" and constraint != "none":
                assert not stats.used_draft
                assert "guide" in " ".join(stats.spec_details)
            else:
                assert stats.used_draft
                if backend != "copy" and constraint == "none":
                    assert driver.drafted > 0
        return [(e.token, e.logprob) for e in events]

    try:
        assert run(True) == run(False)
    finally:
        restore()
