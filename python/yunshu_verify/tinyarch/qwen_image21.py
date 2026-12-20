"""Synthetic Qwen-Image 2.1 pipeline with reduced components for serving checks."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .. import paths

ARCH = "qwen_image21"
PROFILE = {
    "source": str(paths.MODELS_SECONDARY / "Qwen/Qwen-Image-2.1"),
    "hf_repo": "Qwen/Qwen-Image-2.1",
    "revision": "d26bb61231c349cf6b7896fa83353113880e1ba3",
}


def tiny_configs(configs: dict) -> dict:
    cfg = copy.deepcopy(configs)
    text = cfg["text_encoder"]["text_config"]
    text.update(
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_hidden_layers=2,
    )
    text["rope_scaling"]["mrope_section"] = [12, 10, 10]
    cfg["text_encoder"]["vision_config"].update(
        depth=2,
        hidden_size=128,
        num_heads=4,
        intermediate_size=256,
        out_hidden_size=256,
        deepstack_visual_indexes=[0, 1],
    )
    cfg["transformer"].update(
        num_layers=2,
        num_attention_heads=4,
        attention_head_dim=32,
        context_in_dim=256,
        axes_dims_rope=[4, 14, 14],
    )
    cfg["vae"].update(base_dim=16, decoder_base_dim=16, num_res_blocks=1)
    return cfg


def build(profile: dict, out: Path) -> dict:
    src = Path(profile["source"])
    if not (src / "transformer" / "config.json").is_file():
        from huggingface_hub import snapshot_download

        scratch = paths.MODELS_SECONDARY.parent / "tmp" / "tiny-src"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="qwen-image21-", dir=scratch) as tmp:
            snapshot_download(
                profile["hf_repo"],
                revision=profile["revision"],
                token=False,
                local_dir=tmp,
                allow_patterns=["*.json", "*.model", "*.txt", "*.jinja"],
            )
            return build({**profile, "source": tmp}, out)

    import mlx.core as mx
    from mflux.models.common.weights.saving.model_saver import ModelSaver
    from mflux.models.qwen21.model.qwen21_text_encoder.text_encoder import (
        QwenImage21TextEncoder,
    )
    from mflux.models.qwen21.model.qwen21_transformer.qwen_image21_transformer import (
        QwenImage21Transformer,
    )
    from mflux.models.qwen21.model.qwen21_vae.vae import QwenImage21VAE
    from mflux.models.qwen21.weights.qwen_image21_weight_definition import (
        QwenImage21WeightDefinition,
    )

    cfg = tiny_configs(
        {
            name: json.loads((src / name / "config.json").read_text())
            for name in ("text_encoder", "transformer", "vae")
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    for name in ("processor", "scheduler"):
        shutil.copytree(src / name, out / name, dirs_exist_ok=True)
    shutil.copy2(src / "model_index.json", out / "model_index.json")
    mx.random.seed(20261117)
    model = SimpleNamespace(
        text_encoder=QwenImage21TextEncoder(cfg["text_encoder"]),
        transformer=QwenImage21Transformer(cfg["transformer"]),
        vae=QwenImage21VAE(cfg["vae"]),
        tokenizers={},
    )
    model.text_encoder.set_dtype(mx.bfloat16)
    model.transformer.set_dtype(mx.bfloat16)
    ModelSaver.save_model(model, None, str(out), QwenImage21WeightDefinition)
    for name, component in cfg.items():
        (out / name / "config.json").write_text(json.dumps(component, indent=2) + "\n")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    size = sum(p.stat().st_size for p in out.rglob("*.safetensors"))
    (out / "TINY.json").write_text(
        json.dumps(
            {
                "source_repo": profile["hf_repo"],
                "revision": profile["revision"],
                "weights": "synthetic",
                "transformer_layers": 2,
                "text_layers": 2,
                "vision_layers": 2,
                "experts": 0,
                "builder_commit": commit,
                "weights_bytes": size,
            },
            indent=2,
        )
        + "\n"
    )
    return {
        "tensors": sum(
            len(json.loads(p.read_text())["weight_map"])
            for p in out.glob("*/model.safetensors.index.json")
        ),
        "bytes": size,
        "diffs": [],
    }
