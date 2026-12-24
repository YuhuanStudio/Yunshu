"""A rope kernel reads position_ids by the batch row of q: every caller of ours hands it one row of ids per row of q.

mlx-vlm's fused MRoPE kernel (0.8.4 and 0.8.6) and our ports read ``[3, B, L]``; ids of shape ``[3, 1, L]`` against
B > 1 are read past the buffer. The four entry points that hand ids to such a kernel are driven here with a fake
kernel that records the shape it was given.
"""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen4.kernels import qwen4_attn_prologue as q4
from yunshu_engine.blocks import attn_chain, attn_stages
from yunshu_engine.mrope import rows_positions

B, L, H, KV, D = 3, 2, 4, 2, 64


@pytest.mark.parametrize("shape", [(3, 1, L), (3, B, L), (1, L), (B, L)])
def test_one_row_is_repeated_and_a_full_batch_is_untouched(shape):
    ids = mx.zeros(shape, mx.int32)
    out = rows_positions(ids, B)
    assert out.shape == (*shape[:-2], B, L)
    assert (out is ids) == (shape[-2] == B)


def test_a_wrong_row_count_is_an_error():
    with pytest.raises(ValueError, match="2 rows for a batch of 3"):
        rows_positions(mx.zeros((3, 2, L)), B)


def _attention():
    norm = SimpleNamespace(weight=mx.ones(D, mx.bfloat16), eps=1e-6)
    rope = SimpleNamespace(
        dim=D, inv_freq=mx.ones(D // 2), position_selector=mx.zeros(D // 2, mx.int32)
    )
    return SimpleNamespace(
        rotary_emb=rope,
        num_attention_heads=H,
        num_key_value_heads=KV,
        q_norm=norm,
        k_norm=norm,
    )


def _recorder(seen, at_index):
    def kernel(*, inputs, **_):
        seen.append(inputs[at_index].shape)
        return mx.zeros(1), mx.zeros(1)

    return kernel


def _ids():
    return mx.zeros((3, 1, L), mx.int32)


def test_qwen4_prologue(monkeypatch):
    seen: list = []
    monkeypatch.setattr(q4, "_kernel", lambda rsqrt: _recorder(seen, 7))
    q = mx.zeros((B, L, H * D * 2), mx.bfloat16)
    k = mx.zeros((B, L, KV * D), mx.bfloat16)
    q4.qk_norm_rope(_attention(), q, k, _ids())
    assert seen == [(3, B, L)]


def test_qwen4_prologue_rows(monkeypatch):
    seen: list = []
    monkeypatch.setattr(q4, "_rope_kernel", lambda: _recorder(seen, 2))
    q = mx.zeros((B, L, H * D * 2), mx.bfloat16)
    k = mx.zeros((B, L, KV * D), mx.bfloat16)
    q4.qk_norm_rope_rows(_attention(), q, k, _ids())
    assert seen == [(3, B, L)]


def test_attn_chain_prologue(monkeypatch):
    seen: list = []
    monkeypatch.setattr(attn_chain, "_prologue_kernel", lambda: _recorder(seen, 5))
    q = mx.zeros((B, L, H * D * 2), mx.bfloat16)
    k = mx.zeros((B, L, KV * D), mx.bfloat16)
    attn_chain.qk_norm_rope(_attention(), q, k, _ids())
    assert seen == [(3, B, L)]


@pytest.mark.parametrize("given", [None, "one_row"])
def test_attn_stages_module_rotary(given):
    seen: list = []

    def apply_rotary(q, k, position_ids, unsqueeze_dim):
        seen.append(position_ids.shape)
        return q, k

    stage = SimpleNamespace(rope=SimpleNamespace(apply_rotary=apply_rotary))
    cls = next(
        c
        for c in vars(attn_stages).values()
        if isinstance(c, type) and "_mrope_apply" in vars(c)
    )
    q = mx.zeros((B, H, L, D))
    cls._mrope_apply(stage, q, q, 0, None if given is None else _ids(), None)
    assert seen == [(3, B, L)]
