"""Model files and adapters (LoRA, LoKr) of the picture models: where they are, which one a name means, and applying one.

Shared by every picture model: the model supplies only the mapping from an adapter's module names to its own modules.
"""

from __future__ import annotations

import os
import urllib.parse
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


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


_SUFFIXES = (
    # kohya / ComfyUI, PEFT / diffusers, and the dotted spelling some trainers write
    (".lora_down.weight", "down"),
    (".lora_up.weight", "up"),
    (".lora_A.default.weight", "down"),
    (".lora_B.default.weight", "up"),
    (".lora_A.weight", "down"),
    (".lora_B.weight", "up"),
    (".lora.down.weight", "down"),
    (".lora.up.weight", "up"),
    # LyCORIS LoKr
    (".lokr_w1_a", "w1_a"),
    (".lokr_w1_b", "w1_b"),
    (".lokr_w2_a", "w2_a"),
    (".lokr_w2_b", "w2_b"),
    (".lokr_w1", "w1"),
    (".lokr_w2", "w2"),
    (".alpha", "alpha"),
)
_UNSUPPORTED = (
    (".hada_w1_a", "LoHa"),
    (".lokr_t2", "LoKr with a Tucker core"),
    (".oft_blocks", "OFT"),
    (".dora_scale", "DoRA"),
)


class DiffusionLoRALinear(nn.Module):
    """A LoRA branch around a (quantized) Linear: ``base(x) + scale * (x @ down^T) @ up^T``."""

    def __init__(self, base, down, up, scale):
        super().__init__()
        self.base = base
        self.lora_down = down
        self.lora_up = up
        self._scale = float(scale)

    def __call__(self, x):
        d = self.lora_down.astype(x.dtype)
        u = self.lora_up.astype(x.dtype)
        return self.base(x) + self._scale * ((x @ d.T) @ u.T)


class DiffusionLoKrLinear(nn.Module):
    """A LoKr adapter around a (quantized) Linear: the delta is ``kron(w1, w2)``, applied without building it."""

    def __init__(self, base, w1, w2, scale):
        super().__init__()
        self.base = base
        self.lokr_w1 = w1
        self.lokr_w2 = w2
        self._scale = float(scale)

    def __call__(self, x):
        w1, w2 = self.lokr_w1.astype(x.dtype), self.lokr_w2.astype(x.dtype)
        (a, b), (c, d) = w1.shape, w2.shape
        lead = x.shape[:-1]
        # kron(w1, w2) applied to v is w1 V w2^T with V the (b, d) reshape of v
        delta = w1 @ (x.reshape(*lead, b, d) @ w2.T)
        return self.base(x) + self._scale * delta.reshape(*lead, a * c)


def lora_groups(keys, key_remap=None) -> dict[str, dict[str, str]]:
    """``{module path: {slot: key}}`` of an adapter file's keys; ValueError for a format not served or a key that
    belongs to no known format."""
    remap = key_remap or (lambda k: k)
    groups: dict[str, dict[str, str]] = {}
    unknown: list[str] = []
    for key in keys:
        for mark, label in _UNSUPPORTED:
            if mark in key:
                raise ValueError(f"{label} adapters are not supported")
        rk = remap(key)
        for suffix, slot in _SUFFIXES:
            if rk.endswith(suffix):
                groups.setdefault(rk[: -len(suffix)], {})[slot] = key
                break
        else:
            unknown.append(key)
    if unknown:
        raise ValueError(
            f"not a LoRA or LoKr file: {len(unknown)} keys of another kind, e.g. {unknown[0]}"
        )
    return groups


def _wrap(target, parts: dict, strength: float):
    """The adapter module around ``target`` for one module's tensors."""
    alpha = float(parts["alpha"].reshape(-1)[0]) if "alpha" in parts else None
    if "down" in parts and "up" in parts:
        rank = int(parts["down"].shape[0])
        scale = (rank if alpha is None else alpha) / rank * strength
        return DiffusionLoRALinear(target, parts["down"], parts["up"], scale)
    factor_rank: int | None = None
    factors = []
    for name in ("w1", "w2"):
        if name in parts:
            factors.append(parts[name])
        elif f"{name}_a" in parts and f"{name}_b" in parts:
            factor_rank = int(parts[f"{name}_a"].shape[1])
            factors.append(parts[f"{name}_a"] @ parts[f"{name}_b"])
        else:
            raise ValueError(f"an adapter module is missing its {name} factor")
    # two full LoKr matrices ignore alpha, as LyCORIS does
    scale = (
        strength
        if factor_rank is None or alpha is None
        else alpha / factor_rank * strength
    )
    return DiffusionLoKrLinear(target, factors[0], factors[1], scale)


_WRAPPABLE = (nn.Linear, nn.QuantizedLinear, DiffusionLoRALinear, DiffusionLoKrLinear)


def load_diffusion_lora(path, *, resolve_module, key_remap=None, strength=1.0):
    """Wrap every module an adapter file names. All of it applies or nothing does: a module the model has not is an
    error, so a picture is never made with part of an adapter. Returns ``(restore, applied)`` where ``restore`` is
    ``[(parent, attr, original)]`` (unwrap in reverse order)."""
    raw = mx.load(str(path))
    groups = lora_groups(raw, key_remap)
    if not groups:
        raise ValueError("the adapter file holds no weights")
    plan, missing = [], []
    for module, keys in groups.items():
        target, parent, attr = resolve_module(module)
        if isinstance(target, _WRAPPABLE):
            plan.append((parent, attr, keys))
        else:
            missing.append(module)
    if missing:
        shown = ", ".join(missing[:3])
        raise ValueError(
            f"the adapter does not fit this model: {len(missing)} of {len(groups)} modules are not in it ({shown}). "
            "It was made for another model, or trains the text encoder, which is not supported."
        )
    restore: list = []
    for parent, attr, keys in plan:
        # read again: an earlier adapter of the same request may have wrapped it
        target = getattr(parent, attr)
        wrapped = _wrap(target, {slot: raw[k] for slot, k in keys.items()}, strength)
        setattr(parent, attr, wrapped)
        restore.append((parent, attr, target))
    return restore, len(restore)
