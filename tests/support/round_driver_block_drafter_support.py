"""Shared helpers of test_round_driver_block_drafter.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.round_driver_generic_support import TinyLM, _Out, make, prompt_kwargs  # noqa: E402
from yunshu_engine.round_driver import driver as drv  # noqa: E402


class TapLM(TinyLM):
    """TinyLM with the upstream ``capture_layer_ids`` call: block outputs of those layers, before the norm."""

    def __call__(self, inputs, inputs_embeds=None, cache=None, **kwargs):
        ids = kwargs.pop("capture_layer_ids", None)
        x = self.embed(inputs) if inputs_embeds is None else inputs_embeds
        seen = {}
        for i, (block, c) in enumerate(zip(self.blocks, cache, strict=True)):
            x = block(x, c)
            seen[i] = x
        x = mx.fast.rms_norm(x, None, 1e-6)
        if kwargs.get("logits_to_keep") is not None:
            x = x[:, -kwargs["logits_to_keep"] :]
        out = _Out(self.embed.as_linear(x))
        if ids:
            out.hidden_states = [seen[i] for i in ids]
        return out


class Handle:
    def __init__(self):
        self.stats = SimpleNamespace(
            spec_drafted=0,
            spec_accepted=0,
            spec_rounds=0,
            spec_copy_rounds=0,
            spec_copy_tokens=0,
            spec_mode=None,
        )


def _req(lm, ids, n, h):
    return drv.Request(
        ids,
        n,
        handle=h,
        prompt_kwargs=prompt_kwargs(lm, ids),
        draft=False,
        ngram=True,
    )


def _driver(lm, drafters):
    d = make(lm)
    it = iter(drafters)
    d.row_drafters = SimpleNamespace(make=lambda: next(it))
    return d
