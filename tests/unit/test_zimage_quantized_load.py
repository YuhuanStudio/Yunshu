"""Z-Image transformer stays 4-bit: quantized triplets pass through for QuantizedLinear modules and
are dequantized only for layers the quantizer cannot take (a 4-bit checkpoint loaded 15.3 GB as float16)."""

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.zimage_weights import (
    dequantize_weights,
    load_weights_into,
    quantize_model,
)


def _triplet(prefix: str, out_dim: int = 8, in_dim: int = 64):
    w = mx.random.normal((out_dim, in_dim))
    q, s, b = mx.quantize(w, group_size=64, bits=4)
    return [
        (f"{prefix}.weight", q),
        (f"{prefix}.scales", s),
        (f"{prefix}.biases", b),
    ], w


def test_keep_quantized_passes_the_triplet_through():
    pairs, _ = _triplet("a")
    out = dict(dequantize_weights(pairs, keep_quantized={"a"}))
    assert set(out) == {"a.weight", "a.scales", "a.biases"}
    assert out["a.weight"].dtype == mx.uint32


def test_unlisted_triplet_is_dequantized_to_float16():
    pairs, w = _triplet("a")
    out = dict(dequantize_weights(pairs))
    assert set(out) == {"a.weight"} and out["a.weight"].dtype == mx.float16
    assert mx.allclose(out["a.weight"].astype(mx.float32), w, atol=0.5)


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(64, 8, bias=False), nn.Linear(64, 8, bias=False)]
        self.other = nn.Linear(
            10, 8, bias=True
        )  # 80 elements: not a multiple of the group size


def test_quantized_modules_load_and_match_dequantized_forward():
    pairs0, _ = _triplet("layers.0")
    pairs1, _ = _triplet("layers.1")
    other = [
        ("other.weight", mx.random.normal((8, 10))),
        ("other.bias", mx.zeros((8,))),
    ]
    pairs = pairs0 + pairs1 + other
    m = _Tiny()
    quantize_model(m, {"group_size": 64, "bits": 4}, {k for k, _ in pairs})
    kept = {p for p, mod in m.named_modules() if isinstance(mod, nn.QuantizedLinear)}
    assert kept == {"layers.0", "layers.1"}
    load_weights_into(m, dequantize_weights(pairs, keep_quantized=kept))
    ref = _Tiny()
    load_weights_into(ref, dequantize_weights(pairs))
    x = mx.random.normal((2, 64))
    assert mx.allclose(m.layers[0](x), ref.layers[0](x), atol=1e-2, rtol=1e-2)
    assert m.layers[0].weight.dtype == mx.uint32
