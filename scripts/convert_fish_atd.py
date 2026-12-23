#!/usr/bin/env python3
"""Convert a user-supplied Fish ATD checkpoint to Yunshu's streaming layout.

Run via gpuq (gpuq never stamps files inside a checkpoint directory). No checkpoint is downloaded. Each input shard is read separately;
output is written per layer to bound the quantized working set.
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


def convert(source: Path, destination: Path, bits: int | None) -> None:
    import mlx.core as mx

    # room for the output on the volume it goes to: the source at the target width, and a margin
    weights = sum(f.stat().st_size for f in source.glob("*.safetensors"))
    need = weights * ((bits or 16) + 2) // 16 + 2 * 1024**3
    parent = next(p for p in destination.resolve().parents if p.exists())
    if shutil.disk_usage(parent).free < need:
        raise RuntimeError(
            f"{parent} needs {need / 1024**3:.0f} GiB free for the converted checkpoint"
        )
    config = json.loads((source / "config.json").read_text())
    td = config["turn_detection"]
    ids = list(
        dict.fromkeys(
            [
                *td["turn_token_ids"],
                *td["state_token_ids"].values(),
                td["turn_slot_token_id"],
                td["audio_start_token_id"],
                td["audio_end_token_id"],
                td["audio_pad_token_id"],
            ]
        )
    )
    if len(ids) != 14:
        raise ValueError("expected 14 distinct turn, state, and audio token IDs")
    index = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    out_index = {}
    for shard in sorted(set(index.values())):
        loaded = mx.load(str(source / shard))
        expected = {name for name, filename in index.items() if filename == shard}
        if set(loaded) != expected:
            raise ValueError(f"tensor index mismatch in {shard}")
        groups = defaultdict(list)
        for old in loaded:
            parts = old.split(".")
            group = (
                ".".join(parts[: parts.index("layers") + 2])
                if "layers" in parts
                else parts[0] + ".other"
            )
            groups[group].append(old)
        for group, names in groups.items():
            tensors = {}
            for old in names:
                array = loaded.pop(old)
                if old.startswith("audio_encoder."):
                    key = old
                    if old.startswith("audio_encoder.conv2d") and old.endswith(
                        ".weight"
                    ):
                        array = array.transpose(0, 2, 3, 1)
                elif old.startswith("model.language_model."):
                    key = old.replace(
                        "model.language_model.", "language_model.model.", 1
                    )
                    if old.endswith("embed_tokens.weight"):
                        array = array[mx.array(ids)]
                    if old.endswith("conv1d.weight"):
                        array = array.transpose(0, 2, 1)
                    if old.endswith(
                        (
                            ".input_layernorm.weight",
                            ".post_attention_layernorm.weight",
                            ".q_norm.weight",
                            ".k_norm.weight",
                            "model.norm.weight",
                        )
                    ):
                        array = array.astype(mx.float32) + 1.0
                else:
                    raise ValueError(f"unexpected tensor {old}")
                if (
                    bits
                    and key.startswith("language_model.")
                    and array.ndim == 2
                    and not key.endswith("embed_tokens.weight")
                ):
                    weight, scales, biases = mx.quantize(
                        array, group_size=64, bits=bits
                    )
                    prefix = key.removesuffix(".weight")
                    tensors[key] = weight
                    tensors[prefix + ".scales"] = scales
                    tensors[prefix + ".biases"] = biases
                else:
                    tensors[key] = array
            filename = f"{shard.removesuffix('.safetensors')}-{group}.safetensors"
            mx.save_safetensors(str(destination / filename), tensors)
            out_index.update({key: filename for key in tensors})
            del tensors
        del groups, loaded
    metadata = {
        "source_model_type": "fish_atd",
        "bits": bits,
        "group_size": 64 if bits else None,
        "token_ids": ids,
        "source_config": config,
    }
    (destination / "yunshu_atd.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (destination / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": out_index}, indent=2) + "\n"
    )
    for filename in ("LICENSE", "NOTICE", "mel_calibration.json"):
        shutil.copy2(source / filename, destination / filename)
    with (destination / "NOTICE").open("a") as notice:
        notice.write(
            "\nYunshu converted this checkpoint, pruned unused token rows, and "
            + (
                f"quantized backbone matrices to {bits}-bit affine."
                if bits
                else "preserved backbone precision."
            )
            + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", dest="destination", type=Path, required=True)
    parser.add_argument("--bits", choices=("bf16", "8", "4"), default="8")
    args = parser.parse_args()
    convert(
        args.source, args.destination, None if args.bits == "bf16" else int(args.bits)
    )


if __name__ == "__main__":
    main()
