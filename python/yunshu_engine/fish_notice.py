"""Fish Audio attribution for user-supplied checkpoints, without importing MLX."""

import json
import re
from pathlib import Path


def fish_audio_notice(model_path: str | Path) -> str | None:
    path = Path(model_path)
    try:
        notice = path / "NOTICE"
        text = notice.read_text() if notice.is_file() else ""
        if "Fish Audio Materials" in text:  # what a conversion of ours writes
            return text
        config_path = path / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text())
        else:
            metadata = json.loads((path / "yunshu_atd.json").read_text())
            config = metadata.get("source_config", {})
        if config.get("model_type") not in {
            "fish_atd",
            "fish_omni",
            "fish_drama3",
            "fish_qwen3_omni",  # S2 Pro
        }:
            return None
        if text:
            return text
        license_path = path / "LICENSE"
        if not license_path.is_file():
            license_path = path / "LICENSE.md"
        if not license_path.is_file():
            return "The Fish Audio licence notice is missing from this checkpoint."
        license_text = license_path.read_text()
        if "FISH AUDIO RESEARCH LICENSE" in license_text.upper():
            return (
                "This model is licensed under the Fish Audio Research License, Copyright © 39 AI, INC. All Rights "
                "Reserved. Research and non-commercial use only; commercial use needs a separate licence from "
                "Fish Audio."
            )
        version = re.search(
            r"Fish Audio Community License, Version (1\.[01])", license_text
        )
        if version:
            return (
                "These Fish Audio Materials are licensed under the Fish Audio Community "
                f"License, Version {version.group(1)}. Copyright © 39 AI, INC. All Rights Reserved."
            )
        return "The Fish Audio licence notice is missing from this checkpoint."
    except (OSError, ValueError, AttributeError):
        return None
