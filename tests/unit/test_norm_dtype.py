"""A norm with fp32 weights keeps bf16 activations bf16 (kernels/norm_dtype.py), on the CPU stream."""

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.kernels.norm_dtype import keep_input_dtype


def test_only_the_wide_norm_changes_and_only_its_dtype():
    with mx.stream(mx.cpu):
        model = nn.Sequential(nn.RMSNorm(8), nn.RMSNorm(8))
        model.layers[1].weight = model.layers[1].weight.astype(mx.bfloat16)
        x = mx.random.normal((2, 8)).astype(mx.bfloat16)
        before = model.layers[0](x)
        assert before.dtype == mx.float32
        assert keep_input_dtype(model) == 1 and keep_input_dtype(model) == 0
        after = model.layers[0](x)
        assert after.dtype == mx.bfloat16
        assert mx.allclose(after, before.astype(mx.bfloat16)).item()
        assert model.layers[0](x.astype(mx.float32)).dtype == mx.float32
