"""fishaudio/drama-3-int4 (GPTQ fields before any Marlin repack) into the layout mlx-audio loads.

Nothing is quantized again: a GPTQ word holds value k at bits 4*(k%8), as an MLX 4-bit word does, so ``qweight``
transposed is the MLX weight, and ``(q - 8) * scale`` is MLX's ``q * scale + bias`` with bias = -8 * scale. The
scales are stored in bf16 (theirs are fp16) so the activations keep their type. Everything else is mapped as
mlx-audio's own converter maps the source checkpoint.
"""

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

GROUP = 128
EXPERT = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate|up|down)_proj\.(qweight|scales)"
)
PACKED_EIGHTS = -2004318072  # 0x88888888 as int32: every zero point is 8


def mlx_name(layer: str, proj: str) -> str:
    return f"backbone.model.layers.{layer}.mlp.switch_mlp.{proj}_proj"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True, help="new, empty directory")
    args = parser.parse_args()

    import mlx.core as mx
    from mlx_audio.tts.models.fish_drama3 import convert as up

    if args.dst.exists() and any(args.dst.iterdir()):
        raise SystemExit(f"{args.dst} is not empty")
    args.dst.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.src / "config.json").read_text())
    band = slice(config["semantic_start_token_id"], config["semantic_end_token_id"] + 1)
    eos = config["eos_token_id"]
    num_experts = config["text_config"]["num_experts"]
    writer = up.ShardWriter(args.dst)
    quantized: dict[str, dict] = {}

    def add_quantized(path, qweight, scales):
        """qweight [..., K/8, N] int32, scales [..., K/G, N]."""
        weight = mx.swapaxes(qweight, -1, -2).view(mx.uint32)
        scales = mx.swapaxes(scales, -1, -2).astype(mx.bfloat16)
        writer.add(f"{path}.weight", weight)
        writer.add(f"{path}.scales", scales)
        writer.add(f"{path}.biases", scales * -8)
        quantized[path] = {"group_size": GROUP, "bits": 4}

    index = json.loads((args.src / "model.safetensors.index.json").read_text())
    experts: dict[str, dict] = defaultdict(dict)
    dense: dict[str, dict] = defaultdict(dict)
    for shard in sorted(set(index["weight_map"].values())):
        tensors = mx.load(str(args.src / shard))
        for name in sorted(tensors):
            value = tensors[name]
            if match := EXPERT.fullmatch(name):
                layer, expert, proj, field = match.groups()
                experts[layer][(int(expert), proj, field)] = value
                if len(experts[layer]) == 6 * num_experts:
                    parts = experts.pop(layer)
                    for p in ("gate", "up", "down"):
                        add_quantized(
                            mlx_name(layer, p),
                            *(
                                mx.stack([parts[(e, p, f)] for e in range(num_experts)])
                                for f in ("qweight", "scales")
                            ),
                        )
            elif name.endswith((".qweight", ".scales", ".qzeros", ".g_idx")):
                base, field = name.rsplit(".", 1)
                dense[base][field] = value
                if len(dense[base]) == 4:
                    f = dense.pop(base)
                    k = f["g_idx"].size
                    sorted_groups = mx.arange(k) // GROUP
                    if not mx.all(f["qzeros"] == PACKED_EIGHTS).item():
                        raise SystemExit(f"{base}: a zero point is not 8")
                    if not mx.all(f["g_idx"] == sorted_groups).item():
                        raise SystemExit(f"{base}: the columns are reordered")
                    out = "backbone.model." + base.removeprefix(up.SOURCE_PREFIX)
                    add_quantized(out, f["qweight"], f["scales"])
            elif name.startswith(up.SOURCE_PREFIX):
                out = "backbone.model." + name.removeprefix(up.SOURCE_PREFIX)
                if name.endswith("conv1d.weight"):
                    value = value.swapaxes(1, 2)
                if up.SHIFTED_NORMS.search(name):
                    value = value.astype(mx.float32) + 1.0
                writer.add(out, value)
            elif name == "lm_head.weight":
                rows = mx.concatenate([value[band], value[eos : eos + 1]])
                writer.add("semantic_head.weight", rows)
            elif old := next(
                (p for p in up.TOWER_PREFIXES if name.startswith(p)), None
            ):
                out = up.TOWER_PREFIXES[old] + name.removeprefix(old)
                if up.TOWER_NORMS.search(out):
                    value = value.astype(mx.float32) + 1.0
                writer.add(out, value)
            else:
                raise SystemExit(f"unexpected tensor {name}")
        del tensors
        mx.clear_cache()
    if experts or dense:
        raise SystemExit(f"incomplete: {sorted(experts)} {sorted(dense)[:3]}")
    writer.flush()
    config.pop("quantization_config", None)
    config["quantization"] = {"group_size": GROUP, "bits": 4, **quantized}
    config["model_type"] = "fish_drama3"
    (args.dst / "config.json").write_text(json.dumps(config, indent=2))
    for name in up.COPIED_FILES:
        if (args.src / name).exists():
            shutil.copy(args.src / name, args.dst / name)
    up.convert_codec(args.src / "codec.pth", args.dst / "codec.safetensors")
    print(f"{len(quantized)} quantized modules", flush=True)


if __name__ == "__main__":
    main()
