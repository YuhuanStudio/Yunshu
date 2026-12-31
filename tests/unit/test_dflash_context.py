"""DFlash drafter context window (python/yunshu_engine/arch/qwen35/dflash_context.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.speculative.drafters.dflash2")

from tests.support.tf32 import without_tf32  # noqa: E402
from yunshu_engine.arch.qwen35 import dflash_context  # noqa: E402

VOCAB = 512
HIDDEN = 64


def _drafter(layer_types=("sliding_attention", "sliding_attention"), window=9):
    import mlx.nn as nn
    from mlx_vlm.speculative.drafters.dflash2 import DFlash2DraftModel, ModelConfig

    cfg = ModelConfig.from_dict(
        {
            "model_type": "qwen3",
            "hidden_size": HIDDEN,
            "intermediate_size": 128,
            "num_hidden_layers": len(layer_types),
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": VOCAB,
            "layer_types": list(layer_types),
            "sliding_window": window,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "num_target_layers": 4,
            "hidden_act": "silu",
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "dflash_config": {
                "block_size": 4,
                "mask_token_id": VOCAB - 1,
                "target_layer_ids": [0, 2],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 8,
                "selector_top_k": 4,
            },
        }
    )
    d = DFlash2DraftModel(cfg)
    mx.random.seed(0)
    d.update(
        nn.utils.tree_map(
            lambda p: mx.random.normal(p.shape, dtype=mx.float32) * 0.05,
            d.parameters(),
        )
    )
    d.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
    d.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
    return d


def test_context_window_only_for_all_sliding_drafters():
    assert dflash_context.context_window(_drafter()) == 8
    assert (
        dflash_context.context_window(
            _drafter(layer_types=("sliding_attention", "full_attention"))
        )
        is None
    )
    assert dflash_context.context_window(SimpleNamespace()) is None


@without_tf32  # the window's fp32 equivalence needs fp32 matmuls on M5 too
def test_trimmed_hidden_matches_upstream_window():
    """The patched ``_hidden`` sees only the window yet leaves the drafter
    caches and outputs as upstream's in-layer trim does."""
    from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import DFlashDraftModel

    d = _drafter()
    mx.random.seed(1)
    target = mx.random.normal((1, 30, 2 * HIDDEN)) * 0.5
    inputs = mx.array([[5, VOCAB - 1, VOCAB - 1, VOCAB - 1]])

    dflash_context.install()
    patched = DFlashDraftModel._hidden
    # Upstream: the original, wrapped function (closure cell of the patch).
    upstream = patched.__closure__[
        patched.__code__.co_freevars.index("orig_hidden")
    ].cell_contents

    # Compare trimming with identical TF proposal masking on both paths.
    for layer in d.layers:
        object.__setattr__(
            layer.self_attn, "_yunshu_trained_block", d.config.block_size
        )
    ref_cache = d.make_cache()
    ref = upstream(d, inputs, target, ref_cache)
    got_cache = d.make_cache()
    got = patched(d, inputs, target, got_cache)
    mx.eval(ref, got)
    assert mx.allclose(ref, got, atol=1e-5).item()
    for a, b in zip(ref_cache, got_cache, strict=True):
        assert a.offset == b.offset == 30
        ka, va = a.state
        kb, vb = b.state
        assert mx.allclose(ka, kb, atol=1e-5).item()
        assert mx.allclose(va, vb, atol=1e-5).item()
    # A later round with a short context is untouched.
    step = mx.random.normal((1, 3, 2 * HIDDEN)) * 0.5
    ref2 = upstream(d, inputs, step, ref_cache)
    got2 = patched(d, inputs, step, got_cache)
    assert mx.allclose(ref2, got2, atol=1e-5).item()


def test_prefill_retains_only_the_window():
    from mlx_vlm.speculative.utils import SpeculativePrefill

    dflash_context.install()
    d = _drafter(window=9)  # keep 8 positions
    pre = SpeculativePrefill("dflash", d)
    assert pre._yunshu_keep == 8

    def chunk(n):
        return SimpleNamespace(hidden_states=[mx.zeros((1, n, 4)), mx.ones((1, n, 4))])

    for n in (5, 5, 5, 5):
        pre.append(chunk(n))
    # Exactly the window stays: mlx-vlm 0.8.6 crops inside the oldest chunk for a DFlash2 drafter.
    assert [c[0].shape[1] for c in pre.chunks] == [3, 5]
    out = pre.finish(chunk(3))
    assert [h.shape[1] for h in out.hidden_states] == [8, 8]

    # Other drafter kinds keep everything.
    mtp = SpeculativePrefill("mtp", d)
    assert mtp._yunshu_keep is None


def test_non_ring_hidden_applies_configured_tensorfold_mask(monkeypatch):
    from yunshu_engine.arch.qwen35.dflash_ring import block_mask

    dflash_context.install()
    d = _drafter(window=9)
    inputs = mx.full((1, 16), VOCAB - 1, dtype=mx.int32)
    hidden = mx.zeros((1, 30, 2 * HIDDEN))
    original = mx.fast.scaled_dot_product_attention
    seen = []

    def attend(*args, **kwargs):
        mask = kwargs["mask"]
        context = args[1].shape[2] - inputs.shape[1]
        expected = block_mask(
            mx.arange(context, dtype=mx.int32),
            mx.array(context),
            16,
            d.config.block_size,
            9,
        )
        assert mask is not None
        assert mx.array_equal(mask, expected)
        seen.append(mask)
        return original(*args, **kwargs)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", attend)
    mx.eval(d._hidden(inputs, hidden, d.make_cache()))
    assert len(seen) == len(d.layers)
