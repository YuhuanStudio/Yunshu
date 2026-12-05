"""lane_head on a group-128 quantized embedding reads the table as two 64-groups with the scale and bias repeated, exactly like
``LaneLinear.from_quantized`` (F12 audit: lane_head passed group_size 128 with unrepeated scales: a latent bug on a tied head)."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from yunshu_engine.blocks import linear  # noqa: E402


def _embedding(group_size: int):
    mx.random.seed(11)
    emb = nn.QuantizedEmbedding(256, 256, group_size=group_size, bits=4)
    w = (mx.random.normal((256, 256)) * 0.2).astype(mx.bfloat16)
    emb.weight, emb.scales, emb.biases = mx.quantize(w, group_size=group_size, bits=4)
    emb.scales, emb.biases = (
        emb.scales.astype(mx.bfloat16),
        emb.biases.astype(mx.bfloat16),
    )
    mx.eval(emb.parameters())
    return emb


@pytest.mark.parametrize("group_size", [64, 128])
def test_lane_head_equals_the_converted_linear(monkeypatch, group_size):
    # the kernel self-test is a GPU fact, not this test's subject
    monkeypatch.setattr(linear, "eligible", lambda module: True)
    emb = _embedding(group_size)
    head = linear.lane_head(emb)
    ref = linear.LaneLinear.from_quantized(linear.embedding_as_linear(emb))
    assert head.group_size == ref.group_size == 64
    assert head.sbt.shape == ref.sbt.shape
    assert mx.array_equal(head.sbt, ref.sbt).item()
    assert mx.array_equal(head.weight, ref.weight).item()
