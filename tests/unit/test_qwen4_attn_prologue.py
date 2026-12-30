"""Fused Qwen4 attention prologue (q / k norm + MRoPE) equals upstream's ``_prepare_projected_qkv`` bit for bit, and
issues fewer dispatches (13 -> 8 on a 2-row window) (the dispatch count needs the metalrt interposer: skipped without it)."""

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine.arch.qwen4.family import qwen4_first_module
from yunshu_engine.arch.qwen4.kernels import qwen4_attn_prologue as pro

language = qwen4_first_module("language")
config = qwen4_first_module("config")
pytestmark = pytest.mark.skipif(
    language is None or config is None or not mx.metal.is_available(),
    reason="needs mlx-vlm's Qwen4 module and a Metal GPU",
)

H, KV, D = 24, 2, 256


def attention(seed=0):
    cfg = config.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=H,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        rms_norm_eps=1e-6,
        vocab_size=100,
        num_key_value_heads=KV,
        max_position_embeddings=262144,
        head_dim=D,
    )
    at = language.Qwen4ExpAttention(cfg)
    rng = np.random.default_rng(seed)
    at.q_norm.weight = mx.array(
        rng.normal(scale=0.3, size=(D,)).astype(np.float32)
    ).astype(mx.bfloat16)
    at.k_norm.weight = mx.array(
        rng.normal(scale=0.3, size=(D,)).astype(np.float32)
    ).astype(mx.bfloat16)
    return at


def upstream(at):
    return language.Qwen4ExpAttention.__mro__[1]._prepare_projected_qkv


def inputs(length, start, seed, three_axes=True):
    rng = np.random.default_rng(seed)
    q = mx.array(
        rng.normal(scale=2.0, size=(1, length, H * 2 * D)).astype(np.float32)
    ).astype(mx.bfloat16)
    k = mx.array(
        rng.normal(scale=2.0, size=(1, length, KV * D)).astype(np.float32)
    ).astype(mx.bfloat16)
    v = mx.array(rng.normal(size=(1, length, KV * D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    ids = (start + np.arange(length, dtype=np.int64))[None]
    pos = mx.array(np.tile(ids[None], (3, 1, 1))) if three_axes else mx.array(ids)
    return q, k, v, pos


@pytest.mark.parametrize("three_axes", [True, False], ids=["3d_ids", "2d_ids"])
@pytest.mark.parametrize("length", [1, 2, 3, 5, 8, 16, 33, 300])
@pytest.mark.parametrize("start", [0, 4093, 262000])
def test_equals_upstream(length, start, three_axes):
    at = attention()
    q, k, v, pos = inputs(length, start, length + start, three_axes)
    want = upstream(at)(at, q, k, v, None, pos, None, None)
    got = pro.prepare_projected_qkv(at, q, k, v, None, pos, None, None)
    mx.eval(*[a for a in want if a is not None], *[a for a in got if a is not None])
    for name, a, b in zip(
        ("queries", "keys", "values", "gate"), want[:4], got[:4], strict=True
    ):
        assert mx.array_equal(a, b).item(), (
            f"{name} differs at length={length} start={start}"
        )


def test_install_pins_the_patched_signature():
    import inspect

    module = attention()
    pro.install(module)
    pro.install(module)
    cls = type(module)
    assert cls._prepare_projected_qkv._yunshu_prologue
    assert (
        tuple(inspect.signature(pro.prepare_projected_qkv).parameters)
        == pro.EXPECTED_SIGNATURE
    )


def test_dispatches_drop():
    """Needs DYLD_INSERT_LIBRARIES=.../libmetalrt_trace2.dylib (gpuq job); skipped otherwise."""
    from yunshu_engine import gpu_window

    if gpu_window._lib() is None:
        pytest.skip("metalrt interposer not loaded")
    at = attention()
    q, k, v, pos = inputs(
        2, 5000, 1, three_axes=False
    )  # the verifier passes [1, L] ids
    mx.eval(q, k, v, pos)

    def count(fn):
        out = fn()
        mx.eval(*[a for a in out[:4]])  # warm (compile, kernel build)
        mx.synchronize()
        gpu_window.stage_begin()
        out = fn()
        mx.eval(*[a for a in out[:4]])
        mx.synchronize()
        return gpu_window.stage_end()

    base = count(lambda: upstream(at)(at, q, k, v, None, pos, None, None))
    fused = count(lambda: pro.prepare_projected_qkv(at, q, k, v, None, pos, None, None))
    print(f"prologue dispatches: upstream {base}, fused {fused}")
    assert fused <= base - 5, (base, fused)


def test_unsupported_layout_without_positions_falls_back_to_upstream(monkeypatch):
    """No explicit position ids and a layout the kernel does not take (fp32): upstream's method runs, no error.

    The fallback calls ``_BASE[0]``, which only ``install()`` fills: called directly (as here), the test sets it itself,
    so it passes alone and in any order (it used to depend on an earlier test having installed the patch)."""
    at = attention()
    monkeypatch.setattr(pro, "_BASE", [upstream(at)])
    q, k, v, _ = inputs(3, 0, 5)
    q, k, v = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    from mlx_lm.models.cache import KVCache

    want = upstream(at)(at, q, k, v, KVCache(), None, None, None)
    got = pro.prepare_projected_qkv(at, q, k, v, KVCache(), None, None, None)
    for a, b in zip(want[:4], got[:4], strict=True):
        assert mx.array_equal(a, b).item()
