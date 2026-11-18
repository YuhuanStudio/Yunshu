"""Equivalence of the arch/formats preprocessor table with the pre-move detection (HEAD before this change).

The OLD_* predicates are the ``detect_model`` / ``detect_family`` bodies copied verbatim from
``git show HEAD:python/yunshu_engine/model_preprocessor.py`` and ``staged_pipeline.py``; they are the oracle.
"""

import pytest

from yunshu_engine import model_preprocessor as mp
from yunshu_engine import staged_pipeline as sp
from yunshu_engine.arch.formats import preprocessors as pp


def _mt(cfg):
    return cfg.get("model_type", "").lower()


OLD_DETECT = {
    "qwen3_omni": lambda c: any(x in _mt(c) for x in ("qwen3_omni", "qwen2_5_omni")),
    "cosyvoice": lambda c: "cosyvoice" in c.get("model_type", "").lower(),
    "qwen3_tts": lambda c: c.get("model_type", "").lower() == "qwen3_tts",
    "qwen3_asr": lambda c: c.get("model_type", "").lower() == "qwen3_asr",
    "llava": lambda c: _mt(c) in ("llava", "llava_next", "llava_onevision"),
    "qwen_vl": lambda c: any(
        x in _mt(c) for x in ("qwen2_vl", "qwen2_5_vl", "qwen3_vl")
    ),
    "wan_video": lambda c: "wan" in c.get("model_type", "").lower(),
    "glm_ocr": lambda c: (
        "glm" in c.get("model_type", "").lower()
        and "ocr" in c.get("model_type", "").lower()
    ),
    "deepseek_ocr": lambda c: (
        "deepseek" in c.get("model_type", "").lower()
        and "ocr" in c.get("model_type", "").lower()
    ),
    "whisper": lambda c: "whisper" in c.get("model_type", "").lower(),
    "phi_vision": lambda c: "phi3_vision" in _mt(c) or "phi4_vision" in _mt(c),
    "internvl": lambda c: "internvl" in _mt(c),
    "internvl_video": lambda c: "internvl" in _mt(c) and "video" in _mt(c),
    "cohere_vision": lambda c: "cohere2" in _mt(c) and "vision" in _mt(c),
    "ltx_video": lambda c: "ltx" in _mt(c) and "video" in _mt(c),
}

# Old registration order of PreprocessorRegistry._register_defaults (first match wins in detect()).
OLD_ORDER = [
    "qwen3_omni",
    "cosyvoice",
    "qwen3_tts",
    "qwen3_asr",
    "llava",
    "qwen_vl",
    "wan_video",
    "glm_ocr",
    "deepseek_ocr",
    "whisper",
    "phi_vision",
    "internvl_video",
    "internvl",
    "cohere_vision",
    "ltx_video",
]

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


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_each_preprocessor_class_matches_old_detect(model_type):
    cfg = {"model_type": model_type}
    reg = mp.PreprocessorRegistry()
    for family, p in reg._preprocessors.items():
        assert p.detect_model(cfg) == OLD_DETECT[family](cfg), (family, model_type)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_registry_detect_first_match_order_matches_old(model_type):
    cfg = {"model_type": model_type}
    reg = mp.PreprocessorRegistry()
    old = next((f for f in OLD_ORDER if OLD_DETECT[f](cfg)), None)
    got = reg.detect(cfg)
    assert (got.model_family if got else None) == old, model_type


def test_registration_order_is_unchanged():
    reg = mp.PreprocessorRegistry()
    assert list(reg._preprocessors) == OLD_ORDER


@pytest.mark.parametrize("bad", [None, 0])
def test_non_string_model_type_raises_like_old(bad):
    cfg = {"model_type": bad}
    reg = mp.PreprocessorRegistry()
    for family, p in reg._preprocessors.items():
        with pytest.raises(AttributeError):
            OLD_DETECT[family](cfg)
        with pytest.raises(AttributeError):
            p.detect_model(cfg)


def test_missing_model_type_is_no_match_like_old():
    reg = mp.PreprocessorRegistry()
    assert reg.detect({}) is None
    assert all(not OLD_DETECT[f]({}) for f in OLD_ORDER)


def test_detects_every_family_key_is_declared():
    assert set(pp.DETECT) == set(OLD_DETECT)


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


def test_detects_rejects_unknown_family():
    with pytest.raises(KeyError):
        pp.detects("no_such_family", {"model_type": "x"})
