"""Convert openbmb/MiniCPM-o-5_5 (bf16 shards) to the checkpoint Yunshu serves: 4-bit language model, everything else as it is.

    python scripts/convert_minicpm_o.py SOURCE OUT [--delete-source-shards]

Works one shard at a time (memory: about three shards) and goes on where it stopped, so the shards may arrive one by one and,
with ``--delete-source-shards``, leave again: the 73 GB release never has to be on the disk at once. A written shard is read
back and compared before its source is deleted. The release's own Python is not run.

Text weights get their final names; its RMS norms are stored zero-centred (transformers multiplies by ``1 + weight``) and are
shifted here. Vision, audio, projector and speech weights keep their names and dtype; ``arch/minicpm_o/vlm.py`` maps them.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

BASE = {"group_size": 64, "bits": 4, "mode": "affine"}
# the embeddings (0.5 GB each) and the one-row gate of the shared expert, which weighs a whole expert: 8 bits
FINE = {"group_size": 64, "bits": 8, "mode": "affine"}
FINE_PATHS = ("language_model.model.embed_tokens", "language_model.lm_head")
QUANT = re.compile(
    r"(switch_mlp\.(gate|up|down)_proj|shared_expert\.(gate|up|down)_proj|self_attn\.[qkvo]_proj"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))$"
)
NORMS = re.compile(
    r"^language_model\.model\.(norm|.*\.(input_layernorm|post_attention_layernorm|q_norm|k_norm))\.weight$"
)
META = {"format": "mlx", "norms": "one-centred"}
TOKENS = {
    "image_token_id": "<|image_pad|>",
    "video_token_id": "<|video_pad|>",
    "audio_token_id": "<|audio_pad|>",
    "image_start_id": "<image>",
    "image_end_id": "</image>",
    "slice_start_id": "<slice>",
    "slice_end_id": "</slice>",
}
NOT_TEXT = ("vision_config", "audio_config", "tts_config", "slice_config", "auto_map")


def build_config(source: dict, token_id) -> dict:
    """The served config: the text fields the release keeps at its root move into ``text_config``; slots get their ids."""
    if (
        source.get("version") != "5.5"
        or source.get("text_model_type") != "qwen3_5_moe_text"
    ):
        raise SystemExit("not a MiniCPM-o 5.5 checkpoint")
    kinds = source["layer_types"]
    text = {
        k: v for k, v in source.items() if k not in NOT_TEXT and not k.startswith("_")
    }
    text |= {
        "model_type": "qwen3_5_moe_text",
        "full_attention_interval": kinds.index("full_attention") + 1,
        "mtp_num_hidden_layers": 0,  # the release names one layer and ships none
    }
    for key in ("architectures", "text_model_type", "version", "eos_token_id"):
        text.pop(key, None)
    config = {k: source[k] for k in source if k not in ("auto_map", "layer_types")}
    config |= {
        "architectures": ["MiniCPMO55"],
        "model_type": "minicpmo5_5",
        "text_config": text,
        "newline_id": token_id("\n"),
        **{name: token_id(token) for name, token in TOKENS.items()},
    }
    gates = tuple(
        f"language_model.model.layers.{i}.mlp.shared_expert_gate"
        for i in range(len(kinds))
    )
    quant = dict(BASE) | {p: FINE for p in FINE_PATHS + gates}
    config["quantization"] = config["quantization_config"] = quant
    return config


def text_weight(key: str, value) -> list[tuple[str, object]]:
    """Names and shapes of a language weight as mlx-vlm's qwen3_5_moe holds them."""
    key = key.replace("llm.model.", "language_model.model.")
    key = key.replace("llm.lm_head.", "language_model.lm_head.")
    if key.endswith("conv1d.weight"):
        return [(key, value.transpose(0, 2, 1))]
    if key.endswith("experts.gate_up_proj"):
        half = value.shape[1] // 2
        p = key.replace("experts.gate_up_proj", "switch_mlp.")
        return [
            (p + "gate_proj.weight", value[:, :half]),
            (p + "up_proj.weight", value[:, half:]),
        ]
    if key.endswith("experts.down_proj"):
        return [
            (key.replace("experts.down_proj", "switch_mlp.down_proj.weight"), value)
        ]
    if NORMS.search(key):
        return [(key, value + 1.0)]
    return [(key, value)]


def scheme(path: str) -> dict | None:
    if path in FINE_PATHS or path.endswith("mlp.shared_expert_gate"):
        return FINE
    return BASE if path.startswith("language_model.") and QUANT.search(path) else None


def convert_shard(src: Path, dest: Path) -> None:
    import mlx.core as mx

    out = {}
    for key, value in mx.load(str(src)).items():
        pairs = text_weight(key, value) if key.startswith("llm.") else [(key, value)]
        for name, v in pairs:
            path = name.removesuffix(".weight")
            q = scheme(path)
            if q is None:
                out[name] = mx.contiguous(v)
                mx.eval(out[name])
                continue
            parts = mx.quantize(v, group_size=q["group_size"], bits=q["bits"])
            mx.eval(parts)
            out |= dict(
                zip((name, f"{path}.scales", f"{path}.biases"), parts, strict=True)
            )
    part = dest.with_suffix(".part")
    mx.save_safetensors(str(part.with_suffix(".tmp.safetensors")), out, metadata=META)
    part = part.with_suffix(".tmp.safetensors")
    back = mx.load(str(part))
    if back.keys() != out.keys() or not all(
        mx.array_equal(back[k], v, equal_nan=True).item() for k, v in out.items()
    ):
        raise SystemExit(f"{dest.name}: the written file is not what was converted")
    part.rename(dest)
    mx.clear_cache()


def end_tokens(out: Path, token_id) -> None:
    """After a sound the model ends its answer with ``<|tts_eos|>`` (the reference stops there too): one more end token."""
    path = out / "generation_config.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    held = data.get("eos_token_id") or []
    held = held if isinstance(held, list) else [held]
    data["eos_token_id"] = list(dict.fromkeys([*held, token_id("<|tts_eos|>")]))
    path.write_text(json.dumps(data, indent=2))


def copy_file(src: Path, dest: Path) -> None:
    """A side file; a JSON one without the pointers to the release's own Python (``auto_map``), which is never run."""
    if src.suffix != ".json":
        shutil.copyfile(src, dest)
        return
    data = json.loads(src.read_text())
    if isinstance(data, dict) and data.pop("auto_map", None) and "backend" in data:
        # the tokenizer: its class only adds names for tokens that are in tokenizer.json
        data["tokenizer_class"] = "PreTrainedTokenizerFast"
    dest.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def index(out: Path) -> dict:
    """The weight map from the files' headers."""
    weights, total = {}, 0
    for path in sorted(out.glob("model-*-of-*.safetensors")):
        with path.open("rb") as f:
            head = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        if head.pop("__metadata__", {}).get("norms") != META["norms"]:
            raise SystemExit(f"{path.name}: written by an older converter")
        for key, entry in head.items():
            weights[key] = path.name
            total += entry["data_offsets"][1] - entry["data_offsets"][0]
    return {
        "metadata": {"total_size": total},
        "weight_map": dict(sorted(weights.items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--delete-source-shards", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.source / "tokenizer.json"))

    def token_id(text: str) -> int:
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) != 1:
            raise SystemExit(f"{text!r} is not one token")
        return ids[0]

    source = json.loads((args.source / "config.json").read_text())
    config = build_config(source, token_id)
    names = json.loads((args.source / "model.safetensors.index.json").read_text())
    shards = sorted(set(names["weight_map"].values()))
    missing = []
    for name in shards:
        src, dest = args.source / name, args.out / name
        if not dest.exists():
            if not src.exists():
                missing.append(name)
                continue
            convert_shard(src, dest)
            print(name, f"{src.stat().st_size / 1e9:.2f} GB ->", f"{dest.stat().st_size / 1e9:.2f} GB", flush=True)  # fmt: skip
        if args.delete_source_shards:
            src.unlink(missing_ok=True)
    if missing:
        raise SystemExit(f"not complete: {len(missing)} shards are not here yet")
    for path in args.source.iterdir():
        if (
            path.suffix in (".json", ".jinja", ".md")
            and path.name
            not in (
                "config.json",
                "model.safetensors.index.json",
            )
            and path.resolve() != (args.out / path.name).resolve()
        ):
            copy_file(path, args.out / path.name)
    end_tokens(args.out, token_id)
    found = index(args.out)
    (args.out / "model.safetensors.index.json").write_text(json.dumps(found, indent=1))
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"complete: {found['metadata']['total_size'] / 1e9:.2f} GB, {len(found['weight_map'])} arrays")  # fmt: skip


if __name__ == "__main__":
    main()
