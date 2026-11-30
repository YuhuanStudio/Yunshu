"""Shared helpers of test_round_driver_textlm.py (moved to tests/support so other test modules do not import a test module).

A tiny text model is an mlx-vlm text model (``mlx_vlm.models.llama.Model``: ``language_model``, ``get_input_embeddings``): the
class every text-only checkpoint loads as."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.arch import registry  # noqa: E402
from yunshu_engine.round_driver import driver as drv  # noqa: E402
from yunshu_engine.round_driver.composed import ComposedLayer  # noqa: E402
from yunshu_engine.round_driver.layer import language_model  # noqa: E402

VOCAB = 64

ARGS = dict(
    model_type="llama",
    hidden_size=32,
    num_hidden_layers=2,
    intermediate_size=64,
    num_attention_heads=2,
    num_key_value_heads=2,
    rms_norm_eps=1e-5,
    vocab_size=VOCAB,
    max_position_embeddings=512,
)


def tiny_model(seed: int = 0):
    from mlx_vlm.models import llama

    mx.random.seed(seed)
    model = llama.Model(llama.ModelConfig(**ARGS))
    mx.eval(model.parameters())
    return model


def prompt(n: int, salt: int = 1) -> list[int]:
    return [4 + (salt * 7 + 5 * i) % (VOCAB - 4) for i in range(n)]


def request(adapter, ids, n=8, handle=None):
    feats = adapter.get_input_embeddings(
        mx.array(ids, dtype=mx.int32)[None], None, mask=None
    )
    return drv.Request(
        ids,
        n,
        handle=handle if handle is not None else tuple(ids[:3]),
        prompt_kwargs=feats.to_dict(),
        draft=False,
    )


def make(adapter, chunk=8):
    return drv.RoundDriver(
        adapter,
        layer=ComposedLayer(registry.adapter("generic"), language_model(adapter)),
        stop_tokens=set(),
        chunk=chunk,
        apc=None,
    )


def run(d, reqs, join_at=None):
    """Drive ``d`` to idle; each request joins at its step in ``join_at`` (default: all at once)."""
    join_at = join_at or {}
    out: dict = {}
    pending = list(reqs)
    steps = 0
    while d.busy() or pending:
        for r in list(pending):
            if join_at.get(r.handle, 0) <= steps:
                d.add(r)
                pending.remove(r)
        for e in d.step():
            out.setdefault(e.handle, []).append(e.token)
        steps += 1
        assert steps < 500
    return out
