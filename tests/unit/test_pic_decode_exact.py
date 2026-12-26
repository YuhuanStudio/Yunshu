import importlib.util
from pathlib import Path

import mlx.core as mx

spec = importlib.util.spec_from_file_location(
    "pic_decode_exact",
    Path(__file__).parents[2] / "scripts/research/pic_decode_exact.py",
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_differences_are_counted_in_8_bit_pixels():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        a = mx.array([-1.0, 0.0, 1.0, 1.5])
        b = mx.array([-1.0, 0.1, 1.0, 1.0])
        out = probe.differences(a, b)
    finally:
        mx.set_default_device(previous)
    assert out == {"mean": 3.0, "max": 12, "values_differing": 1}
