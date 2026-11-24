"""Which speculative path a Qwen3.5-family model will use.

Order: ``YUNSHU_DRAFT`` (a drafter directory, or ``mtp`` to force the
checkpoint's MTP head, or ``off``), else the automatic choice declared by the serving arch (``MEASURED_DRAFT``): a per-model-type table whose every entry cites the
same-commit A/B run that decided it (DFlash2 drafter found on disk that matches the target's shape, models dir or Hugging Face cache, or the
checkpoint's MTP head). A model type with no measured entry takes the checkpoint's MTP head (``YUNSHU_MTP``); a drafter on disk is never
assumed faster. Plain decode when neither exists.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from . import settings

logger = logging.getLogger(__name__)

# The automatic choice per model type is declared by the arch that serves it (``MEASURED_DRAFT[model_type] = (choice, run)`` in
# the arch package, read through ``arch.registry.declaration``). A drafter on disk is used automatically only where an entry says "dflash".
# Add an entry only with a same-commit A/B (``yunshu-verify ab --cand-env YUNSHU_DRAFT=mtp`` with both arms on one commit) and cite its run id.
FORCE_MTP = ("mtp", "force-mtp")
FORCE_OFF = ("off", "none")


@dataclass(frozen=True)
class SpecChoice:
    kind: str  # "dflash" | "mtp" | "none"
    drafter: str | None  # drafter directory for dflash
    reason: str
    automatic: bool = False


def _text_config(config: dict) -> dict:
    return config.get("text_config") or config


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def drafter_matches(drafter_dir: Path, target_config: dict) -> bool:
    """A DFlash drafter is trained for one target: same hidden size and depth."""
    cfg = _read_json(drafter_dir / "config.json")
    if not cfg or "dflash_config" not in cfg:
        return False
    if not any(drafter_dir.glob("*.safetensors")):
        return False
    text = _text_config(target_config)
    return cfg.get("num_target_layers") == text.get("num_hidden_layers") and cfg.get(
        "hidden_size"
    ) == text.get("hidden_size")


def forced_mismatch(drafter_dir: Path, target_config: dict) -> str | None:
    """Why a forced local drafter cannot serve this target, before any weight loads (None: fine or not local)."""
    cfg = _read_json(drafter_dir / "config.json")
    if not cfg or "dflash_config" not in cfg:
        return None
    text = _text_config(target_config)
    for key, want in (
        ("hidden_size", "hidden_size"),
        ("num_target_layers", "num_hidden_layers"),
    ):
        have, need = cfg.get(key), text.get(want)
        if have is not None and need is not None and have != need:
            return f"does not match this model: drafter {key} {have} != target {want} {need}"
    return None


def is_27b_class(target_config: dict) -> bool:
    text = _text_config(target_config)
    return text.get("num_hidden_layers") == 64 and text.get("hidden_size") == 5120


def _candidate_dirs(models_dir: Path | None) -> list[Path]:
    from .model_discovery import hf_cache_snapshots
    from .paths import models_dir as _models_dir

    base = models_dir or _models_dir()
    found: list[Path] = []
    if base.is_dir():
        # ``org/name`` layout (yunshu pull) and flat layout.
        for pattern in ("*DFlash*", "*/*DFlash*"):
            found += sorted(p for p in base.glob(pattern) if p.is_dir())
    found += [snap for repo, snap, _ in hf_cache_snapshots() if "DFlash" in repo]
    return found


def find_dflash_drafter(
    target_config: dict, models_dir: Path | None = None
) -> str | None:
    for cand in _candidate_dirs(models_dir):
        if drafter_matches(cand, target_config):
            return str(cand)
    return None


def choose(
    target_config: dict,
    *,
    spec_family: bool,
    mtp_capable: bool,
    models_dir: Path | None = None,
) -> SpecChoice:
    if not spec_family:
        return SpecChoice("none", None, "model family has no speculative path")
    override = settings.get("YUNSHU_DRAFT")
    if override:
        low = str(override).lower()
        if low in FORCE_OFF:
            return SpecChoice("none", None, "YUNSHU_DRAFT=off")
        if low in FORCE_MTP:
            if mtp_capable and settings.get_bool("YUNSHU_MTP"):
                return SpecChoice("mtp", None, "YUNSHU_DRAFT=mtp")
            return SpecChoice("none", None, "MTP forced but the checkpoint has no head")
        mismatch = forced_mismatch(Path(str(override)).expanduser(), target_config)
        if mismatch:
            raise ValueError(f"YUNSHU_DRAFT={override} {mismatch}")
        return SpecChoice("dflash", str(override), "YUNSHU_DRAFT")
    model_type = target_config.get("model_type") or _text_config(target_config).get(
        "model_type"
    )
    from .arch import registry

    measured = cast(
        "tuple[str, str] | None",
        registry.declaration("MEASURED_DRAFT", str(model_type)),
    )
    mtp_ok = mtp_capable and settings.get_bool("YUNSHU_MTP")
    if measured is not None and measured[0] == "mtp" and mtp_ok:
        return SpecChoice("mtp", None, f"checkpoint MTP head (measured: {measured[1]})")
    if measured is None and mtp_ok:
        return SpecChoice(
            "mtp",
            None,
            f"checkpoint MTP head (no measured drafter choice for model type {model_type!r})",
        )
    found = find_dflash_drafter(target_config, models_dir)
    if found:
        if measured is not None and measured[0] == "dflash":
            return SpecChoice(
                "dflash",
                found,
                f"DFlash2 drafter found on disk (measured: {measured[1]})",
                True,
            )
        return SpecChoice(
            "dflash",
            found,
            "DFlash2 drafter found on disk (the checkpoint has no usable MTP head)",
            True,
        )
    if mtp_ok:
        return SpecChoice("mtp", None, "checkpoint MTP head")
    return SpecChoice("none", None, "no drafter and no MTP head")
