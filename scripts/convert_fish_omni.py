#!/usr/bin/env python3
"""Convert a local Fish Realtime1-Mini-Thinker checkpoint, shard by shard.

Run on gpuq. The result loads as model_type ``fish_thinker`` (``yunshu_engine/arch/fish_omni``); the MTP
tensors retain their source format.
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


def served_config(source: dict, quantization: dict) -> dict:
    """The checkpoint's config as ``arch/fish_omni`` loads it. Its own model_type has "omni" in it, which names a
    speaking model to the rest of the engine; this one only listens."""
    text = dict(source["text_config"], model_type="qwen3_5_moe_text")
    # text and audio use one position per token, so any split of the rotary half-dim is the same rope
    text["rope_parameters"] = dict(text["rope_parameters"], mrope_section=[11, 11, 10])
    return {
        "model_type": "fish_thinker",
        "architectures": ["FishThinkerModel"],
        "text_config": text,
        "audio_config": source["audio_encoder_config"],
        "audio_token_id": source["audio_pad_token_id"],
        "eos_token_id": source["eos_token_id"],
        "pad_token_id": source["pad_token_id"],
        "vocab_size": text["vocab_size"],
        "quantization": quantization,
    }


def audio_chat_template(template: str) -> str:
    """The shipped template knows no audio part: add one beside its video branch."""
    anchor = "{%- elif 'text' in item %}"
    if template.count(anchor) != 1:
        raise ValueError("chat template layout changed: no single text branch")
    audio = (
        "{%- elif item.type == 'audio' or 'audio' in item %}\n"
        "                {{- '<|audio_start|><|audio_pad|><|audio_end|>' }}\n"
        "            "
    )
    return template.replace(anchor, audio + anchor)


def convert(source: Path, destination: Path, bits: int) -> None:
    import mlx.core as mx

    # room for the output on the volume it goes to: the source at the target width, and a margin
    weights = sum(f.stat().st_size for f in source.glob("*.safetensors"))
    need = weights * (bits + 2) // 16 + 2 * 1024**3
    parent = next(p for p in destination.resolve().parents if p.exists())
    if shutil.disk_usage(parent).free < need:
        raise RuntimeError(
            f"{parent} needs {need / 1024**3:.0f} GiB free for the converted checkpoint"
        )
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
                    # the GDN depthwise conv stays dense, as every Qwen3.5 checkpoint ships it
                    if (
                        array.ndim >= 2
                        and name.endswith(".weight")
                        and not name.endswith("conv1d.weight")
                    ):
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
    config = served_config(config, quantization)
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (destination / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": out_index}, indent=2) + "\n"
    )
    (destination / "chat_template.jinja").write_text(
        audio_chat_template((source / "chat_template.jinja").read_text())
    )
    for name in (
        "LICENSE",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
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
