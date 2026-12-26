"""Model files of the picture models (LoRA, LoKr, ControlNet): where they are and which one a name means.

Adapters are applied by ``mflux_layer.apply_adapters``.
"""

from __future__ import annotations

import os
import urllib.parse
from pathlib import Path


def model_file_dirs(model_path: str | Path, *kinds: str) -> list[Path]:
    """Where a picture model's extra files (LoRA, ControlNet) are looked for: the configured models directory and
    the directory the served model sits in, each with its ``kinds`` subfolders (``loras``, ``controlnet``, ...).
    Never the working directory. A symlink inside one of them is followed, wherever it points."""
    from .paths import models_dir

    out: list[Path] = []
    for root in (models_dir(), Path(model_path).expanduser().parent):
        for d in (root, *(root / k for k in kinds)):
            if d.is_dir() and d not in out:
                out.append(d)
    return out


def _safetensors_in(dirs: list[Path]) -> list[Path]:
    return [
        d / name
        for d in dirs
        for name in sorted(os.listdir(d))
        if name.endswith(".safetensors") and (d / name).is_file()
    ]


def _looked_in(dirs: list[Path]) -> str:
    return ", ".join(str(d) for d in dirs) or "no models directory exists"


def resolve_lora_file(name: str, dirs: list[Path]) -> Path:
    """``<lora:NAME:..>`` to a file: the whole name (also URL-decoded), else the one file that contains it. Only
    files listed in ``dirs`` can match, so a name from a prompt never reaches outside them."""
    wanted = name.lower().removesuffix(".safetensors")
    files = [p for p in _safetensors_in(dirs) if "controlnet" not in p.name.lower()]

    def stems(p: Path) -> set[str]:
        both = (p.name.lower(), urllib.parse.unquote(p.name).lower())
        return {n.removesuffix(".safetensors") for n in both}

    for p in files:
        if wanted in stems(p):
            return p
    hits = [p for p in files if any(wanted in n for n in stems(p))]
    if len(hits) == 1:
        return hits[0]
    if hits:
        names = ", ".join(urllib.parse.unquote(p.name) for p in hits[:5])
        raise ValueError(f"LoRA '{name}' is ambiguous: {names}. Give the whole name.")
    raise ValueError(f"LoRA '{name}' was not found (looked in: {_looked_in(dirs)})")


def resolve_controlnet_file(dirs: list[Path], family: str = "z-image") -> Path:
    """The ControlNet weights for ``family`` (``z-image`` or ``qwen``), which the file name must say; a Z-Image
    model also takes a file that names no family."""
    files = [p for p in _safetensors_in(dirs) if "controlnet" in p.name.lower()]
    named = [p for p in files if family in p.name.lower().replace("_", "-")]
    if not named and family == "z-image":
        named = [p for p in files if "qwen" not in p.name.lower()]
    files = named
    if not files:
        raise ValueError(
            f"no ControlNet weights (*controlnet*.safetensors) in: {_looked_in(dirs)}"
        )
    return files[0]
