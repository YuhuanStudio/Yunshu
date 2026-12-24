"""The oMLX routed-MoE decode / verify kernels on a tiny Flash-Next-shaped block at 2, 3 and 4-bit experts (Flash-Next's oQ2.5e checkpoint is
2-bit in 45 of 48 MoE blocks and 3-bit in the other 3; the gate was (4, 5, 6, 8), so every block declined and moe_1row stayed 0): the plan is
built and the kernel output matches the stock block. Needs the Qwen4 module of mlx-vlm and a Metal GPU."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from yunshu_engine.arch.qwen4.family import qwen4_first_module
from yunshu_engine.arch.qwen4.kernels import omlx_decode as od
from yunshu_engine.kernels import router_fp32

language = qwen4_first_module("language")
config = qwen4_first_module("config")
pytestmark = pytest.mark.skipif(
    language is None or config is None or not mx.metal.is_available(),
    reason="needs mlx-vlm's Qwen4 module and a Metal GPU",
)
HIDDEN, INTER, EXPERTS, TOP_K = 512, 512, 128, 8


def block(bits, seed=0):
    cfg = config.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        shared_expert_intermediate_size=INTER,
        moe_intermediate_size=INTER,
        rms_norm_eps=1e-6,
        vocab_size=100,
        max_position_embeddings=4096,
    )
    b = language.Qwen4ExpSparseMoeBlock(cfg)
    rng = np.random.default_rng(seed)
    from mlx.utils import tree_flatten, tree_unflatten

    b.update(
        tree_unflatten(
            [
                (
                    k,
                    mx.array(
                        rng.normal(scale=0.05, size=v.shape).astype(np.float32)
                    ).astype(mx.bfloat16),
                )
                for k, v in tree_flatten(b.parameters())
            ]
        )
    )

    def pick(path, m):
        if path == "gate" or not hasattr(m, "to_quantized"):
            return False
        return {
            "group_size": 64,
            "bits": bits if "switch_mlp" in path else 8,
            "mode": "affine",
        }

    nn.quantize(b, class_predicate=pick)
    mx.eval(b.parameters())
    b.eval()
    router_fp32.install(b)  # as served: every router in fp32
    return b


@pytest.fixture(autouse=True)
def _enabled():
    od._DISABLED = False
    yield


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_one_token_decode_plan_builds_and_matches_the_stock_block(bits):
    b = block(bits)
    # Seed the input draw: mx.random.normal reads the process-wide generator, so the sample
    # depends on which tests ran earlier on this xdist worker — the same coupling that made
    # test_fn_moe_accuracy flip on the 12-16 tip gate. Probe rsi/m3-s50-seed-probe2.log: seed 0
    # gives err/scale 0.004-0.006 at every bit width, 3-5x under the 0.02 budget (kernel and
    # stock share the router selection, so there is no near-tie lottery here — only rounding).
    mx.random.seed(0)
    x = mx.random.normal((1, 1, HIDDEN)).astype(mx.bfloat16)
    want = b(x)
    got = od.decode_moe(b, x)
    assert got is not None, (od.blocker_of(b), od._fold_blockers(b))
    mx.eval(got, want)
    err = float(mx.max(mx.abs(got.astype(mx.float32) - want.astype(mx.float32))))
    scale = float(mx.max(mx.abs(want.astype(mx.float32))))
    print(
        "moe-kernel max abs err",
        err,
        "of scale",
        scale,
        "bitwise",
        bool(mx.array_equal(got, want)),
    )
    assert err <= 0.02 * scale + 1e-3, (err, scale)


@pytest.mark.parametrize("bits", [2, 3])
def test_verify_window_matches_the_stock_block(bits):
    b = block(bits)
    mx.random.seed(
        0
    )  # seeded input draw (see the decode test: unseeded, the sample is worker-state)
    x = mx.random.normal((3, HIDDEN)).astype(mx.bfloat16)
    want = b(x[None])[0]
    got = od.verify_moe(b, x)
    assert got is not None, (od.blocker_of(b), od._fold_blockers(b))
    mx.eval(got, want)
    err = float(mx.max(mx.abs(got.astype(mx.float32) - want.astype(mx.float32))))
    scale = float(mx.max(mx.abs(want.astype(mx.float32))))
    print(
        "moe-kernel max abs err",
        err,
        "of scale",
        scale,
        "bitwise",
        bool(mx.array_equal(got, want)),
    )
    assert err <= 0.02 * scale + 1e-3, (err, scale)


@pytest.mark.parametrize("rows", [2, 8, 9, 12, 16])
@pytest.mark.parametrize("bits", [2, 4])
def test_a_verify_pack_wider_than_8_rows_is_bit_equal_to_per_row_decode(rows, bits):
    """omlx c74dada8 (12-21): their fused router took 8 rows while the routed kernels took 16, so a 9..16-row verify window changed greedy output. Ours
    runs a wider pack in chunks of 8 through the same fused router: every row of a 2..16-row pack must equal the one-token decode of that row, bit for bit."""
    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as hc

    b = block(bits)
    mx.random.seed(1)
    x = mx.random.normal((rows, HIDDEN)).astype(mx.bfloat16)
    got = hc.chunked_window_moe(b, x)
    assert got is not None, (od.blocker_of(b), od._fold_blockers(b))
    want = mx.concatenate(
        [
            od.decode_moe(b, x[r : r + 1].reshape(1, 1, -1)).reshape(1, HIDDEN)
            for r in range(rows)
        ],
        axis=0,
    )
    mx.eval(got, want)
    assert got.shape == want.shape == (rows, HIDDEN)
    assert bool(mx.array_equal(got, want)), float(
        mx.max(mx.abs(got.astype(mx.float32) - want.astype(mx.float32)))
    )
