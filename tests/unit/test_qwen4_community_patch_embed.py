"""mlx-community/Qwen4-35B-A3B-4bit stores the vision patch embedding flattened, as mlx-lm lays it out: 2 axes where the
conv wants 5. mlx-vlm 0.8.4 transposed it and the load failed (B-223); 0.8.6 reshapes it first."""

from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.qwen3_vl.vision import VisionModel

KEY = "patch_embed.proj.weight"


def test_a_flattened_patch_embedding_becomes_the_conv_weight():
    config = SimpleNamespace(
        hidden_size=8, in_channels=3, temporal_patch_size=2, patch_size=4
    )
    stub = SimpleNamespace(config=config)
    out = VisionModel.sanitize(stub, {KEY: mx.zeros((8, 2 * 4 * 4 * 3))})
    assert out[KEY].shape == (8, 2, 4, 4, 3)
