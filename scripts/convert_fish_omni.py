#!/usr/bin/env python3
"""Convert a local Fish Realtime1-Mini-Thinker checkpoint, shard by shard.

Run on gpuq. The resulting files still require Yunshu's fish_omni model and
processor, which are not yet implemented. MTP tensors retain their source format.
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


def convert(source: Path, destination: Path, bits: int) -> None:
    import mlx.core as mx

    for volume, minimum in (
        (Path("/Volumes/Micron"), 70),
        (Path("/Volumes/P5Plus"), 110),
    ):
        if shutil.disk_usage(volume).free < minimum * 1024**3:
            raise RuntimeError(f"{volume} has less than {minimum} GiB free")
    config = json.loads((source / "config.json").read_text())
    index = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    out_index = {}
    quantization = {"group_size": 64, "bits": bits}
    for shard in sorted(set(index.values())):
        loaded = mx.load(str(source / shard))
        expected = {name for name, filename in index.items() if filename == shard}
        if set(loaded) != expected:
            raise ValueError(f"tensor index mismatch in {shard}")
        groups = defaultdict(list)
        for name in loaded:
            parts = name.split(".")
            group = (
                ".".join(parts[: parts.index("layers") + 2])
                if "layers" in parts
                else parts[0] + ".other"
            )
            groups[group].append(name)
        for group, names in groups.items():
            tensors = {}
            for old in names:
                value = loaded.pop(old)
                if old.startswith("mtp."):
                    tensors[old] = value
                    continue
                if old.startswith("audio_encoder."):
                    if old.startswith("audio_encoder.conv2d") and old.endswith(
                        ".weight"
                    ):
                        value = value.transpose(0, 2, 3, 1)
                    tensors[old] = value
                    continue
                if old.startswith("model.language_model."):
                    key = old.replace(
                        "model.language_model.", "language_model.model.", 1
                    )
                elif old == "lm_head.weight":
                    key = "language_model.lm_head.weight"
                else:
                    raise ValueError(f"unexpected tensor {old}")
                if old.endswith("conv1d.weight"):
                    value = value.transpose(0, 2, 1)
                if old.endswith(
                    (
                        ".input_layernorm.weight",
                        ".post_attention_layernorm.weight",
                        ".q_norm.weight",
                        ".k_norm.weight",
                        "model.norm.weight",
                    )
                ):
                    value = value.astype(mx.float32) + 1.0
                if key.endswith(".mlp.experts.gate_up_proj"):
                    gate, up = mx.split(value, 2, axis=1)
                    stem = key.removesuffix("experts.gate_up_proj") + "switch_mlp."
                    entries = [
                        (stem + "gate_proj.weight", gate),
                        (stem + "up_proj.weight", up),
                    ]
                elif key.endswith(".mlp.experts.down_proj"):
                    entries = [
                        (
                            key.removesuffix("experts.down_proj")
                            + "switch_mlp.down_proj.weight",
                            value,
                        )
                    ]
                else:
                    entries = [(key, value)]
                for name, array in entries:
                    if array.ndim >= 2 and name.endswith(".weight"):
                        precision = (
                            8
                            if name.endswith(
                                (".mlp.gate.weight", ".mlp.shared_expert_gate.weight")
                            )
                            else bits
                        )
                        weight, scales, biases = mx.quantize(
                            array, group_size=64, bits=precision
                        )
                        prefix = name.removesuffix(".weight")
                        tensors.update(
                            {
                                name: weight,
                                prefix + ".scales": scales,
                                prefix + ".biases": biases,
                            }
                        )
                        if precision != bits:
                            quantization[prefix] = {"group_size": 64, "bits": precision}
                    else:
                        tensors[name] = array
            filename = f"{shard.removesuffix('.safetensors')}-{group}.safetensors"
            mx.save_safetensors(str(destination / filename), tensors)
            out_index.update({name: filename for name in tensors})
            del tensors
        del loaded
    config["quantization"] = quantization
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (destination / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": out_index}, indent=2) + "\n"
    )
    for name in (
        "LICENSE",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)
    (destination / "NOTICE").write_text(
        "These Fish Audio Materials are licensed under the Fish Audio Community License, Version 1.1. Copyright © 39 AI, INC. All Rights Reserved.\n\nYunshu converted the checkpoint layout and quantized the text backbone; the audio tower and MTP tensors retain source precision.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=(2, 3, 4, 8), default=4)
    args = parser.parse_args()
    convert(args.source, args.output, args.bits)


if __name__ == "__main__":
    main()
