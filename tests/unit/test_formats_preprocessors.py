"""Equivalence of the arch/formats preprocessor table with the pre-move detection (HEAD before this change).

The OLD_* predicates are the ``detect_model`` / ``detect_family`` bodies copied verbatim from
``staged_pipeline.py``; they are the oracle.
"""

import pytest

from yunshu_engine import staged_pipeline as sp

# Old registration order of PreprocessorRegistry._register_defaults (first match wins in detect()).

OLD_FAMILY_PATTERNS = {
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


def _old_detect_family(model_id: str) -> str:
    model_lower = model_id.lower()
    for family, patterns in OLD_FAMILY_PATTERNS.items():
        for pattern in patterns:
            if pattern in model_lower:
                return family
    return "generic"


MODEL_TYPES = sorted(
    {
        "qwen3_omni",
        "qwen2_5_omni",
        "qwen3_omni_moe",
        "cosyvoice",
        "cosy-voice",
        "qwen3_tts",
        "qwen3_asr",
        "llava",
        "llava_next",
        "llava_onevision",
        "qwen2_vl",
        "qwen2_5_vl",
        "qwen3_vl",
        "wan",
        "wan2_2",
        "glm4v_ocr",
        "glm_ocr",
        "glm",
        "ocr",
        "deepseek_ocr",
        "deepseek",
        "whisper",
        "phi3_vision",
        "phi4_vision",
        "internvl",
        "internvl_video",
        "internvl_chat",
        "cohere2_vision",
        "cohere2",
        "vision",
        "ltx_video",
        "ltx",
        "video",
        # near misses and case variants
        "llava_nextx",
        "qwen3_tts_x",
        "qwen3_asr2",
        "taiwan",
        "deepseek-ocr",
        "QWEN3_TTS",
        "Qwen3-VL",
        "COHERE2-VISION",
        "LTX-VIDEO",
        "InternVL",
        "",
        "unknown_model",
        "qwen3_5",
        "wanx",
    }
)














@pytest.mark.parametrize(
    "model_id",
    [
        "",
        "Qwen2-VL-7B",
        "qwen2.5-vl",
        "QWEN3-VL-8B",
        "llava-next-34b",
        "llava-onevision-0.5b",
        "CosyVoice-300M",
        "cosy-voice",
        "qwen2-audio-7b",
        "Qwen3_Omni_MoE",
        "qwen-omni",
        "qwen-audio-chat",
        "whisper-large",
        "FLUX.2-klein",
        "z-image-turbo",
        "zimage",
        "Qwen3.5-27B",
        "gemma-4",
        "nothing-here",
        "flux2-dev",
        "qwen_omni_x",
    ],
)
def test_staged_detect_family_matches_old(model_id):
    assert sp.ModelPreprocessorRegistry.detect_family(model_id) == _old_detect_family(
        model_id
    )


def test_staged_detect_family_none_raises_like_old():
    with pytest.raises(AttributeError):
        _old_detect_family(None)
    with pytest.raises(AttributeError):
        sp.ModelPreprocessorRegistry.detect_family(None)


def test_staged_patterns_are_the_table():
    assert sp.ModelPreprocessorRegistry._FAMILY_PATTERNS == OLD_FAMILY_PATTERNS
    assert list(sp.ModelPreprocessorRegistry._FAMILY_PATTERNS) == list(
        OLD_FAMILY_PATTERNS
    )


