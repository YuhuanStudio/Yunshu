"""Smoke-test Thinker tensor conversion with a synthetic checkpoint on gpuq."""

import importlib.util
import json
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np


def main():
    path = Path(__file__).resolve().parents[1] / "convert_fish_omni.py"
    spec = importlib.util.spec_from_file_location("fish_converter", path)
    assert spec and spec.loader
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "source"
        destination = Path(directory) / "output"
        source.mkdir()
        rng = np.random.default_rng(41)
        gate_up = rng.normal(size=(2, 128, 64)).astype(np.float32)
        down = rng.normal(size=(2, 64, 64)).astype(np.float32)
        tensors = {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": mx.array(gate_up),
            "model.language_model.layers.0.mlp.experts.down_proj": mx.array(down),
            "mtp.layers.0.mlp.experts.0.down_proj.weight": mx.ones((64, 64)),
            "audio_encoder.conv2d1.weight": mx.ones((2, 1, 3, 3)),
        }
        mx.save_safetensors(str(source / "model-00001.safetensors"), tensors)
        (source / "model.safetensors.index.json").write_text(
            json.dumps(
                {"weight_map": dict.fromkeys(tensors, "model-00001.safetensors")}
            )
        )
        (source / "config.json").write_text("{}")
        (source / "LICENSE").write_text("synthetic fixture")
        converter.convert(source, destination, 4)
        index = json.loads((destination / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        loaded = {}
        for filename in set(index.values()):
            loaded.update(mx.load(str(destination / filename)))
        for proj, expected in (
            ("gate", gate_up[:, :64]),
            ("up", gate_up[:, 64:]),
            ("down", down),
        ):
            prefix = f"language_model.model.layers.0.mlp.switch_mlp.{proj}_proj"
            # exact check: the converter's packed weights, scales and biases equal mx.quantize on the same
            # tensor, byte for byte (a copy forces a contiguous layout, as the converter's split slice is not)
            want = mx.quantize(mx.array(expected), group_size=64, bits=4)
            got = tuple(loaded[prefix + s] for s in (".weight", ".scales", ".biases"))
            for label, w, g in zip(
                ("weight", "scales", "biases"), want, got, strict=True
            ):
                same = (
                    w.dtype == g.dtype
                    and w.shape == g.shape
                    and bool(mx.array_equal(w, g))
                )
                print(
                    f"{proj} {label}: dtype {g.dtype} shape {g.shape} identical {same}"
                )
                assert same, f"{proj} {label} differs from mx.quantize"
            restored = mx.dequantize(*got, group_size=64, bits=4)
            error = np.abs(np.array(restored) - expected)
            step = np.array(got[1])
            print(
                f"{proj} max quantization error {error.max():.6f}, max step {np.abs(step).max():.6f}"
            )
            assert np.all(error <= np.abs(step) * 0.5 + 1e-6), "error above half a step"
        assert loaded["audio_encoder.conv2d1.weight"].shape == (2, 3, 3, 1)
        assert "mtp.layers.0.mlp.experts.0.down_proj.weight" in loaded
    print("complete")


if __name__ == "__main__":
    main()
