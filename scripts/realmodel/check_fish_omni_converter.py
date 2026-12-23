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
            step = np.abs(np.array(got[1]))
            # mx.quantize may clip the end of the range (it keeps the larger edge exact); the packed bytes above are
            # already identical to it, so here only bound the rest: inside the representable range the error is
            # half a step, and clipped elements are rare
            low = np.array(got[2])
            high = low + 15 * np.array(got[1])
            lo, hi = np.minimum(low, high), np.maximum(low, high)
            inside = (expected >= lo - 1e-6) & (expected <= hi + 1e-6)
            print(
                f"{proj} max error {error.max():.6f} max step {step.max():.6f} "
                f"clipped {int((~inside).sum())}/{inside.size}"
            )
            assert np.all(error[inside] <= step.repeat(64, -1)[inside] * 0.5 + 1e-6)
            # independent round-to-nearest with the stored scale and bias, clamped to 0..15, must reproduce it
            scale_full = np.array(got[1]).repeat(64, -1)
            bias_full = low.repeat(64, -1)
            levels = np.clip(np.rint((expected - bias_full) / scale_full), 0, 15)
            assert (
                np.abs(levels * scale_full + bias_full - np.array(restored)).max()
                < 1e-4
            )
        assert loaded["audio_encoder.conv2d1.weight"].shape == (2, 3, 3, 1)
        assert "mtp.layers.0.mlp.experts.0.down_proj.weight" in loaded
    print("complete")


if __name__ == "__main__":
    main()
