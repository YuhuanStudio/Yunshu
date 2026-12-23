"""The audio tower computes in float32 from bfloat16 weights and hands on the weights' dtype."""

import pytest

mx = pytest.importorskip("mlx.core")

from mlx.utils import tree_map  # noqa: E402

from yunshu_engine.turn_detect.audio_encoder import AudioEncoder  # noqa: E402


def test_bfloat16_weights_give_the_float32_result_rounded_once():
    mx.random.seed(3)
    model = AudioEncoder(width=32, heads=4, ffn=48, layers=3, channels=4, output_dim=16)
    model.update(tree_map(lambda a: a.astype(mx.bfloat16), model.parameters()))
    mel = mx.random.normal((128, 200))
    served = model(mel)
    assert served.dtype == mx.bfloat16
    model.set_dtype(mx.float32)
    exact = model(mel)
    assert exact.dtype == mx.float32
    assert mx.array_equal(served, exact.astype(mx.bfloat16)).item()
