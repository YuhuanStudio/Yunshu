"""Family-keyed data for the staged pipeline: the ordered family -> model-id substring patterns that
``yunshu_engine.staged_pipeline`` scans."""

from __future__ import annotations

import re
from typing import Any

HINTS: list[tuple[re.Pattern, str]] = []

# Ordered (family, model-id substrings): the first family with a matching substring wins (old _FAMILY_PATTERNS).
STAGED_FAMILIES: dict[str, list[str]] = {
    "qwen_vlm": [
        "qwen-vl",
        "qwen2-vl",
        "qwen2.5-vl",
        "qwen3-vl",
        "qwen2_5_vl",
        "qwen2_vl",
    ],
    "llava_vlm": ["llava", "llava-next", "llava-onevision"],
    "cosyvoice": ["cosyvoice", "cosy-voice"],
    "qwen_omni": [
        "qwen-omni",
        "qwen2_omni",
        "qwen3_omni",
        "qwen2-audio",
        "qwen3_omni_moe",
    ],
    "qwen_audio": ["qwen-audio", "qwen2-audio"],
    "whisper": ["whisper"],
    "flux": ["flux", "flux2", "klein"],
    "z_image": ["z-image", "zimage"],
}

TABLE: dict[str, Any] = {"staged_families": STAGED_FAMILIES}

