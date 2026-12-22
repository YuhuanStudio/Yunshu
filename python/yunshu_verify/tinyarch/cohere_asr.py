"""Small synthetic Cohere Transcribe 2 architecture for structural tests."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from .. import paths

ARCH = "cohere_asr"
PROFILE = {
    "source": str(paths.MODELS_PRIMARY / "CohereLabs/cohere-transcribe-2.0"),
    "hf_repo": "CohereLabs/cohere-transcribe-2.0",
    "revision": "e7a14c47621a0b2f905fe22e42f601ac0e218201",
}


def tiny_config(real: dict) -> dict:
    cfg = copy.deepcopy(real)
    cfg["encoder_config"].update(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=512,
        subsampling_conv_channels=32,
    )
    cfg["decoder_config"].update(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=512,
        encoder_hidden_size=256,
    )
    cfg["alignment_head_config"].update(
        word_timestamp_layer=1,
        word_boundary_layer=1,
        hidden_size=32,
    )
    return cfg


def build(profile: dict, out: Path) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2 import Model

    src = Path(profile["source"])
    if not (src / "config.json").is_file():
        from huggingface_hub import snapshot_download

        scratch = paths.MODELS_SECONDARY.parent / "tmp" / "tiny-src"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cohere-asr-", dir=scratch) as tmp:
            snapshot_download(
                profile["hf_repo"],
                revision=profile["revision"],
                token=False,
                local_dir=tmp,
                allow_patterns=["*.json", "*.model", "*.txt"],
            )
            return build({**profile, "source": tmp}, out)
    cfg = tiny_config(json.loads((src / "config.json").read_text()))
    mx.random.seed(20261117)
    model = Model(cfg)
    weights = dict(tree_flatten(model.parameters()))
    mx.eval(list(weights.values()))
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "generation_config.json",
    ):
        if (src / name).is_file():
            shutil.copy2(src / name, out / name)
    if (src / "alignment_tokenizer").is_dir():
        shutil.copytree(
            src / "alignment_tokenizer", out / "alignment_tokenizer", dirs_exist_ok=True
        )
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    mx.save_safetensors(
        str(out / "model.safetensors"), weights, metadata={"format": "mlx"}
    )
    size = (out / "model.safetensors").stat().st_size
    try:
        builder_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        builder_commit = "unknown"
    (out / "TINY.json").write_text(
        json.dumps(
            {
                "source_repo": profile["hf_repo"],
                "revision": profile["revision"],
                "weights": "synthetic",
                "encoder_layers": 2,
                "decoder_layers": 2,
                "experts": 0,
                "builder_commit": profile.get("builder_commit", builder_commit),
                "weights_bytes": size,
            },
            indent=2,
        )
        + "\n"
    )
    return {"tensors": len(weights), "bytes": size, "diffs": []}
