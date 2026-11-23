"""The round driver's GatedDeltaNet mix takes the fused conv+silu and Q/K norm-scale kernels and stays
bit-identical to the unfused expression (concat + conv1d + silu + rms_norm). Needs Metal (gpuq)."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_vlm.models.qwen3_5.language")

from mlx_vlm.models.cache import ArraysCache  # noqa: E402
from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update  # noqa: E402

pytestmark = pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="Metal kernel needs the GPU"
)


class _Cache(ArraysCache):
    def __init__(self):
        super().__init__(2)
        self.cache = [
            (mx.random.normal((1, 3, 1024)) * 0.5).astype(mx.bfloat16),
            (mx.random.normal((1, 4, 128, 128)) * 0.1).astype(mx.float32),
        ]

    def update_window(self, index, values, n):
        self.cache[index] = values[:, -n:]

    def advance(self, n):
        pass


def _unfused(layer, qkv, z, b, a, cache):
    S = qkv.shape[1]
    z = z.reshape(1, S, -1, layer.head_v_dim)
    conv_input = mx.concatenate([cache[0], qkv], axis=1)
    cache.update_window(0, conv_input, 3)
    conv_out = nn.silu(layer.conv1d(conv_input))
    q, k, v = [
        t.reshape(1, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [layer.key_dim, 2 * layer.key_dim], -1),
            [layer.num_k_heads, layer.num_k_heads, layer.num_v_heads],
            [layer.head_k_dim, layer.head_k_dim, layer.head_v_dim],
            strict=True,
        )
    ]
    inv = k.shape[-1] ** -0.5
    q = (inv**2) * mx.fast.rms_norm(q, None, 1e-6)
    k = inv * mx.fast.rms_norm(k, None, 1e-6)
    out, _ = gated_delta_update(
        q, k, v, a, b, layer.A_log, layer.dt_bias, use_kernel=True, cache=cache
    )
    return layer.norm(out, z).reshape(1, S, -1)


