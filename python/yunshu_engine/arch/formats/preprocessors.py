"""Family-keyed media preprocessor data: model_type detection rules and the staged-pipeline name patterns.

``TABLE["detect"]`` maps a preprocessor family (its ``model_family``) to a predicate over the lower-cased
``model_type``: ``exact`` (membership in the names), ``any`` (any name is a substring) or ``all`` (every name is a
substring). ``detects`` is the one lookup; ``yunshu_engine.model_preprocessor`` registers its classes in the same
order as before and asks here. ``TABLE["staged_families"]`` holds the ordered family -> model-id substring patterns
that ``yunshu_engine.staged_pipeline`` scans; it is a separate table with its own keys and is not merged with the
detect rules.
"""

from __future__ import annotations

import re
from typing import Any

HINTS: list[tuple[re.Pattern, str]] = []

DETECT: dict[str, tuple[str, tuple[str, ...]]] = {
    "qwen3_omni": ("any", ("qwen3_omni", "qwen2_5_omni")),
    "cosyvoice": ("any", ("cosyvoice",)),
    "qwen3_tts": ("exact", ("qwen3_tts",)),
    "qwen3_asr": ("exact", ("qwen3_asr",)),
    "llava": ("exact", ("llava", "llava_next", "llava_onevision")),
    "qwen_vl": ("any", ("qwen2_vl", "qwen2_5_vl", "qwen3_vl")),
    "wan_video": ("any", ("wan",)),
    "glm_ocr": ("all", ("glm", "ocr")),
    "deepseek_ocr": ("all", ("deepseek", "ocr")),
    "whisper": ("any", ("whisper",)),
    "phi_vision": ("any", ("phi3_vision", "phi4_vision")),
    "internvl": ("any", ("internvl",)),
    "internvl_video": ("all", ("internvl", "video")),
    "cohere_vision": ("all", ("cohere2", "vision")),
    "ltx_video": ("all", ("ltx", "video")),
}

# Default registration order of the media preprocessors: (module, class). Same order as before the arch move.
# More specific classes come before broader ones: InternVLVideo before InternVLImage (which matches any "internvl").
_LOCAL = "yunshu_engine.model_preprocessor"
DEFAULT_ORDER: tuple[tuple[str, str], ...] = (
    (_LOCAL, "QwenOmniAudioPreprocessor"),
    (_LOCAL, "CosyVoicePhonemePreprocessor"),
    (_LOCAL, "Qwen3TTSPreprocessor"),
    (_LOCAL, "Qwen3ASRPreprocessor"),
    (_LOCAL, "LLaVAImagePreprocessor"),
    (_LOCAL, "QwenVLImagePreprocessor"),
    (_LOCAL, "WanVideoPreprocessor"),
    ("yunshu_engine.arch.glm.preprocess", "GLMOCRPreprocessor"),
    ("yunshu_engine.arch.deepseek.preprocess", "DeepSeekOCRPreprocessor"),
    (_LOCAL, "WhisperSpeechPreprocessor"),
    (_LOCAL, "PhiVisionPreprocessor"),
    ("yunshu_engine.arch.internvl.preprocess", "InternVLVideoPreprocessor"),
    ("yunshu_engine.arch.internvl.preprocess", "InternVLImagePreprocessor"),
    ("yunshu_engine.arch.cohere.preprocess", "CohereVisionPreprocessor"),
    (_LOCAL, "LTXVideoPreprocessor"),
)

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

TABLE: dict[str, Any] = {"detect": DETECT, "staged_families": STAGED_FAMILIES}


def detects(family: str, model_config: dict) -> bool:
    """True when ``model_config['model_type']`` (lower-cased) matches the family's detect rule."""
    model_type = model_config.get("model_type", "").lower()
    kind, names = DETECT[family]
    if kind == "exact":
        return model_type in names
    if kind == "any":
        return any(x in model_type for x in names)
    return all(x in model_type for x in names)
