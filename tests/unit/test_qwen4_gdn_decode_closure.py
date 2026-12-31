"""The planned one-row GDN decode of Qwen4 (``qwen4_decode``, the closure the prework patch installs) on a tiny
quantized layer: the bits of the per-call path it replaces, and stock mlx-vlm's output within rounding."""

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
if mx.default_device() != mx.gpu:  # pragma: no cover
    pytest.skip("the fused kernels need the GPU", allow_module_level=True)

import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_map  # noqa: E402
from mlx_vlm.models.cache import ArraysCache  # noqa: E402
from mlx_vlm.models.qwen4_exp.config import TextConfig  # noqa: E402
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedDeltaNet  # noqa: E402

from yunshu_engine.kernels import install_registry  # noqa: E402
from yunshu_engine.kernels.omlx_q4 import gdn_prework  # noqa: E402

HIDDEN = 256


def tiny_layer():
    cfg = TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=2,
        num_experts_per_tok=1,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        vocab_size=16,
        max_position_embeddings=64,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
    )
    mx.random.seed(3)
    module = Qwen4ExpGatedDeltaNet(cfg)
    module.update(tree_map(lambda x: x.astype(mx.bfloat16), module.parameters()))
    module.update_modules(
        {
            name: nn.QuantizedLinear.from_linear(
                getattr(module, name), group_size=group, bits=bits
            )
            for name, bits, group in (
                ("in_proj_qkv", 4, 64),
                ("in_proj_z", 6, 64),
                ("in_proj_b", 6, 64),
                ("in_proj_a", 6, 64),
                ("out_proj", 5, 128),
            )
        }
    )
    module.eval()
    mx.eval(module.parameters())
    return module


def decode(module, steps):
    cache = ArraysCache(size=2)
    cache[0] = mx.zeros((1, 3, gdn_prework._gdn_dims(module).conv_dim), mx.bfloat16)
    cache[1] = mx.zeros((1, *gdn_prework._gdn_dims(module).state_shape), mx.float32)
    out = []
    for x in steps:
        out.append(module(x, None, cache))
        mx.eval(out[-1], cache[0], cache[1])
    return out, cache[0], cache[1]


@pytest.fixture(autouse=True)
def _restore_patches():
    yield
    install_registry.restore_all()


def bits(a):
    return a.view(mx.uint16 if a.dtype == mx.bfloat16 else mx.uint32)


def test_the_planned_decode_is_the_per_call_path(monkeypatch):
    """With the one-row output tile off, every bit of the per-call path. With it on, the same recurrent state bits
    and an output that differs only by the tile's rounding (a few bf16 ULP)."""
    from yunshu_engine.kernels.model_bindings import prepare

    module = tiny_layer()
    root = nn.Module()
    root.layer = module
    assert gdn_prework.apply_qwen35_gdn_prework_patch(root, prepare(root))
    assert gdn_prework._qwen4_decode_plan(module) is not None, (
        "the layer is not planned"
    )
    mx.random.seed(5)
    steps = [mx.random.normal((1, 1, HIDDEN)).astype(mx.bfloat16) for _ in range(6)]

    def run(**switches):
        with monkeypatch.context() as m:
            for name, value in switches.items():
                m.setattr(gdn_prework, name, value)
            module.__dict__.pop("_omlx_qwen4_decode_plan", None)
            return decode(module, steps)

    def same(a, b):
        return mx.array_equal(bits(a), bits(b)).item()

    def close(a, b):
        return mx.allclose(
            a.astype(mx.float32), b.astype(mx.float32), rtol=2e-2, atol=2e-2
        ).item()

    per_call = run(_QWEN4_DECODE_PLAN_ENABLED=False)
    monkeypatch.setattr(gdn_prework, "_QWEN4_DECODE_ENGAGED_LOGGED", False)
    planned = run()
    assert gdn_prework._QWEN4_DECODE_ENGAGED_LOGGED, "the planned closure did not run"
    stock_out = run(_QWEN4_DECODE_QMV=False)
    with monkeypatch.context() as m:
        m.setattr(gdn_prework, "_is_qwen4_gdn", lambda _module: False)
        stock = decode(module, steps)

    for got in (planned, stock_out):
        assert same(got[1], per_call[1]) and same(got[2], per_call[2])
    assert all(same(a, b) for a, b in zip(stock_out[0], per_call[0], strict=True))
    assert all(close(a, b) for a, b in zip(planned[0], per_call[0], strict=True))
    assert all(close(a, b) for a, b in zip(planned[0], stock[0], strict=True))
