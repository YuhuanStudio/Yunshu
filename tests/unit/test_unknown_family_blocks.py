"""Blocks and probes written against one family's spelling must not crash a request on another's (zero-adaptation census findings):
Mixtral's attention names its heads ``num_heads``, Ministral-3 passes an attention scale before the mask, DeepSeek-V3's latent
attention has no ``q_proj``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn  # noqa: E402

from yunshu_engine import fallbacks  # noqa: E402
from yunshu_engine.blocks import attn_plain  # noqa: E402
from yunshu_engine.blocks.native import BlockedAttention  # noqa: E402
from yunshu_engine.round_driver import dense  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def test_head_counts_reads_every_upstream_spelling_and_the_projection_widths():
    assert attn_plain.head_counts(
        SimpleNamespace(num_heads=8, num_key_value_heads=2)
    ) == (8, 2)
    assert attn_plain.head_counts(SimpleNamespace(n_heads=4, n_kv_heads=1)) == (4, 1)
    widths = SimpleNamespace(
        head_dim=16,
        q_proj=SimpleNamespace(weight=mx.zeros((64, 32))),
        k_proj=SimpleNamespace(weight=mx.zeros((32, 32))),
    )
    assert attn_plain.head_counts(widths) == (4, 2)
    with pytest.raises(AttributeError):
        attn_plain.head_counts(SimpleNamespace())


def test_binding_a_module_it_cannot_read_fails_the_bind_not_a_request():
    with pytest.raises(AttributeError):
        attn_plain.PlainGQA.bind(SimpleNamespace(), None, 0)


class _Scaled(nn.Module):
    def __call__(self, x, attn_scale, mask, cache):  # ministral3's convention
        return x + 1


class _Block:
    kind = "plain_gqa"

    def native(self, x, mask=None, cache=None, **kw):
        raise AssertionError("the block must not run on a call it cannot read")


def test_a_layer_that_passes_more_than_mask_and_cache_runs_the_models_own_module():
    fallbacks.reset()
    bound = SimpleNamespace(attention=lambda i: _Block())
    wrapped = BlockedAttention(_Scaled(), bound, 0)
    out = wrapped(mx.zeros((1, 2)), 3.0, None, None)
    assert float(out[0, 0]) == 1.0
    assert fallbacks.counts()["native_attention_signature"]["count"] == 1


def test_rows_unexact_names_a_family_without_plain_projections_instead_of_raising():
    # latent q: no q_proj
    attn = SimpleNamespace(
        k_proj=nn.Linear(4, 4), v_proj=nn.Linear(4, 4), o_proj=nn.Linear(4, 4)
    )
    layer = SimpleNamespace(
        self_attn=attn,
        mlp=SimpleNamespace(
            gate_proj=nn.Linear(4, 4),
            up_proj=nn.Linear(4, 4),
            down_proj=nn.Linear(4, 4),
        ),
    )
    lm = SimpleNamespace(
        model=SimpleNamespace(layers=[layer], embed_tokens=nn.Embedding(8, 4))
    )
    why = dense.rows_unexact(lm)
    assert why is not None and "no plain q/k/v/o" in why


class _KwModule(nn.Module):
    # Qwen2-VL's layer passes position_ids by keyword
    def __call__(self, x, mask=None, cache=None, position_ids=None):
        return x + 2


class _StrictBlock:
    kind = "sliding_window_attention"

    def native(self, x, mask=None, cache=None):
        raise AssertionError(
            "the block takes no position_ids: the model's own module must run"
        )


def test_a_layer_that_passes_keywords_the_block_does_not_take_runs_the_models_own_module():
    fallbacks.reset()
    bound = SimpleNamespace(attention=lambda i: _StrictBlock())
    wrapped = BlockedAttention(_KwModule(), bound, 0)
    out = wrapped(mx.zeros((1, 2)), None, None, position_ids=mx.zeros((3, 1, 2)))
    assert float(out[0, 0]) == 2.0
    assert "position_ids" in fallbacks.counts()["native_attention_signature"]["first"]


def test_mask_and_cache_by_keyword_still_reach_the_block():
    seen = {}

    class Block:
        kind = "plain_gqa"

        def native(self, x, mask=None, cache=None):
            seen.update(mask=mask, cache=cache)
            return x

    wrapped = BlockedAttention(
        _KwModule(), SimpleNamespace(attention=lambda i: Block()), 0
    )
    wrapped(mx.zeros((1, 2)), mask="m", cache="c")
    assert seen == {"mask": "m", "cache": "c"}
