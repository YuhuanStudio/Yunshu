"""Where a MiniMax-H3 checkpoint set lives. No MLX import: the model manager calls ``is_h3_bundle`` while classifying a
directory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Bundle:
    """The files of one H3 checkpoint set (the layout of ``appautomaton/minimax-h3-base-8bit-mlx``)."""

    root: Path
    dit: Path
    text_encoder: Path
    video_vae: Path
    audio_vae: Path
    tokenizer: Path
    turbo_lora: Path | None = (
        None  # optional community Turbo LoRA (adapters/minimax-h3-turbo/*.safetensors)
    )


def find_bundle(model_path: str | Path) -> Bundle | None:
    """The bundle under ``model_path``, or None if any component is missing (so ``None`` also answers "is this an H3
    directory")."""
    root = Path(model_path)

    def first(pattern: str) -> Path | None:
        hits = sorted(root.glob(pattern))
        return hits[0] if hits else None

    dit = first("mlx-8bit/dit_fl2va_*.safetensors") or first(
        "mlx-*/dit_fl2va_*.safetensors"
    )
    te = first("mlx-8bit/te_*.safetensors") or first("mlx-*/te_*.safetensors")
    vv = first("bf16/vae/minimax_h3_video_vae_*.safetensors")
    av = first("bf16/vae/minimax_h3_audio_vae_*.safetensors")
    tok = root / "tokenizer" / "tokenizer.json"
    if dit and te and vv and av and tok.is_file():
        lora = first(
            "adapters/minimax-h3-turbo/minimax_h3_turbo_v4_step600_ema.safetensors"
        ) or first("adapters/minimax-h3-turbo/*.safetensors")
        return Bundle(root, dit, te, vv, av, tok, lora)
    return None


def is_h3_bundle(model_path: str | Path) -> bool:
    return find_bundle(model_path) is not None
