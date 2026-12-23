"""The layout arithmetic of scripts/research/fish_precision_probe.py."""

import importlib.util
from pathlib import Path

import pytest

PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "fish_precision_probe.py"
)
spec = importlib.util.spec_from_file_location("fish_precision_probe", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_bits_and_group_from_shapes():
    assert run.quantization_of(2048, 256, 32) == (4, 64)
    assert run.quantization_of(2048, 512, 16) == (8, 128)
    with pytest.raises(ValueError):
        run.quantization_of(2048, 255, 32)


def test_the_scripts_it_builds_on_are_there():
    assert run.load_script("fish_thinker_quality").CORPUS
    assert run.load_script(
        "check_fish_thinker_parity", "realmodel"
    ).reference_layer_weights


def test_the_mlx_calls_exist_and_agree_on_tiny_shapes():
    """On the CPU stream: the quantized kernels against the same product on the dequantized matrix."""
    import mlx.core as mx

    with mx.stream(mx.cpu):
        mx.random.seed(0)
        picks = mx.array([[0, 2], [1, 1], [2, 0]], dtype=mx.uint32)
        for shape, x in (((3, 8, 64), (3, 1, 1, 64)), ((8, 64), (3, 64))):
            w, s, b = mx.quantize(mx.random.normal(shape), group_size=32, bits=4)
            bits, group = run.quantization_of(64, w.shape[-1], s.shape[-1])
            assert (bits, group) == (4, 32)
            quantized, apply = run.quantized_forms(mx, w, s, b, picks, group, bits)
            dense = mx.dequantize(
                w, s, b, group_size=group, bits=bits, dtype=mx.float32
            )
            a = mx.random.normal(x)
            got, want = quantized(a), apply(dense, a)
            assert got.shape == want.shape
            assert mx.allclose(got, want, atol=1e-3)
        inds, scores = run.routes(mx, mx.array([[1.0, 3.0, 2.0, 0.0]]), 2)
        assert sorted(inds[0].tolist()) == [1, 2]
        assert abs(float(scores.sum()) - 1) < 1e-6
        assert run.positions_of(mx, 4, 5).shape == (3, 4, 5)
