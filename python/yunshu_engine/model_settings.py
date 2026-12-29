# Upstream (inspired): jundot/omlx (Apache-2.0) omlx/model_settings.py @ deb9f00a
"""Per-model settings: the few knobs a checkpoint carries in its own ``model_settings.json``.

Inspired by oMLX's per-model config system. Only fields the engine reads exist here (a field nothing read was a silent
no-op for a user who set it); a key the file carries that is not one of them is logged, never ignored quietly.
Keys, readers and loading rules: docs/guides/MODEL_SETTINGS.md.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ModelSettings:
    """Per-model runtime configuration, read from ``model_settings.json`` in the model directory."""

    # KV cache precision of the decode rows, the values of ``YUNSHU_KV_PRECISION`` (None = the global setting);
    # an explicit global ``bf16`` wins over this file
    kv_precision: str | None = None
    # the checkpoint's default for the chat template's ``enable_thinking`` (None = the template's own)
    enable_thinking: bool | None = None
    # override the routed-expert count of a MoE checkpoint (0 = the model's own)
    moe_top_k: int = 0
    # bits a picture checkpoint is quantized to as it loads (0 = the checkpoint's own, i.e. as it stands on disk).
    # LOSSY: 8 keeps composition and colour (READY-S145 measured 1.8 of 255 mean pixel difference against the
    # same checkpoint with nothing asked, over one prompt at one seed), 4 composes differently (27.9). It spares a
    # person the second tool and the second download of making a smaller copy first. A level the checkpoint's own
    # files already carry wins over this, per component, and nothing is refused or rewritten on disk; the engine
    # warns per part and the stats say what runs (image_engine.quantize_stats). The peak of a load is measured, not
    # the file's size: an already-quantized checkpoint peaks at its own size, and one quantized at load peaks below
    # it (READY-S145).
    quantize: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Export the set fields as a flat dict.

        A field left at its unset sentinel is not exported: ``None``, or ``0`` for the two counts,
        which both mean "the checkpoint's own". ``False`` is a value and not a sentinel, so an
        ``enable_thinking`` of ``false`` is exported.
        """
        return {
            name: value
            for name in self.__dataclass_fields__
            if (value := getattr(self, name)) is not None
            and not (value == 0 and not isinstance(value, bool))
        }

    def apply_overrides(self, overrides: dict[str, Any]) -> list[str]:
        """Apply an override dict. Returns the changed field names; unknown keys are logged."""
        changed = []
        for key, value in overrides.items():
            if key not in self.__dataclass_fields__:
                logger.warning(
                    "model_settings.json: unknown key %r ignored (known: %s)",
                    key,
                    ", ".join(self.__dataclass_fields__),
                )
                continue
            if value is None or getattr(self, key) == value:
                continue
            if key in ("moe_top_k", "quantize"):
                value = int(value)
            elif key == "enable_thinking":
                flag = _as_bool(value)
                if flag is None:
                    logger.warning(
                        "model_settings.json: %s must be true or false, got %r — ignored",
                        key,
                        value,
                    )
                    continue
                value = flag
            elif key == "kv_precision":
                value = str(value)
            setattr(self, key, value)
            changed.append(key)
        return changed


def _as_bool(value: Any) -> bool | None:
    """The boolean a ``model_settings.json`` value means, or ``None`` when it means nothing.

    ``bool(value)`` is not it: ``bool("false")`` is True, so a file that spells the setting the way
    a shell or an environment file does would turn it on. The JSON spellings (and the two integers)
    are read; anything else is refused by the caller with a log line rather than guessed.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def load_model_settings(model_path: str, model_id: str) -> ModelSettings:
    """Load the per-model settings from ``model_settings.json`` in the model directory (defaults when absent)."""
    settings = ModelSettings()
    settings_path = Path(model_path) / "model_settings.json"
    if settings_path.exists():
        try:
            with open(settings_path) as f:
                overrides = json.load(f)
            settings.apply_overrides(overrides)
            logger.info(
                "Loaded model settings of %s from %s: %d fields",
                model_id,
                settings_path,
                len(overrides),
            )
        except Exception:
            logger.warning(
                "Failed to load model settings from %s", settings_path, exc_info=True
            )
    return settings
