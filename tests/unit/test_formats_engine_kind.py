"""arch/formats/engine_kind lookups equal the pre-move model_manager logic (git HEAD 53c4dbee1).

The OLD_* literals and the ``old_*`` functions are frozen copies of the inline code that model_manager carried before
the move (the remap dict, the vision / diffusion / arch-keyword tuples, the gemma4 assistant rule, and the raw
``model_type == "embedding_gemma2"`` check). The new lookups must agree with them on every table key, on near-miss
names, on empty / None / non-string input and on case variants.
"""

import json

import pytest

from yunshu_engine.arch.formats import engine_kind

OLD_REMAP = {
    "mistral": "llama",
    "llava": "mistral3",
    "phi-msft": "phixtral",
    "falcon_mamba": "mamba",
    "joyai_llm_flash": "deepseek_v3",
    "kimi_k2": "deepseek_v3",
    "qwen2_5_vl": "qwen2_vl",
    "minimax_m2": "minimax",
    "iquestcoder": "llama",
}
OLD_VISION = ("qwen2_vl", "qwen3_vl", "qwen3_vl_moe", "mistral3", "pixtral")
OLD_ARCH_KEYWORDS = ("vl", "vision", "omni", "florence", "pixtral")
OLD_DIFFUSION = ("flux", "sd3", "sdxl", "z_image", "stable-diffusion", "lance")
OLD_EMBEDDING = "embedding_gemma2"


def old_remap(model_type):
    return OLD_REMAP.get(model_type, model_type)


def old_is_vision(remapped):
    return remapped in OLD_VISION


def old_is_vision_arch(arch):
    return any(k in arch.lower() for k in OLD_ARCH_KEYWORDS)


def old_is_diffusion(model_type):
    return model_type in OLD_DIFFUSION


def old_is_assistant(model_type):
    return model_type.startswith("gemma4") and "assistant" in model_type


def old_is_embedding(model_type):
    return model_type == OLD_EMBEDDING


NEAR_MISSES = [
    "",
    " ",
    "gemma4",
    "gemma4_assistant",
    "xgemma4_assistant",
    "gemma4-assistant",
    "gemma4 assistant",
    "qwen3_vl_",
    "qwen3_vl_moe_x",
    "embedding_gemma",
    "embedding_gemma2 ",
    "Embedding_Gemma2",
    "EMBEDDING_GEMMA2",
    "embedding-gemma2",
    "z-image",
    "Flux",
    "SDXL",
    "Pixtral",
    "VL",
    "Vision",
    "mistral3x",
    "phi_msft",
]
NON_STR = [None, 0, 1.5, ["embedding_gemma2"], {"embedding_gemma2": 1}, ("flux",)]


def _names():
    names = set(OLD_REMAP) | set(OLD_REMAP.values()) | set(OLD_VISION)
    names |= set(OLD_ARCH_KEYWORDS) | set(OLD_DIFFUSION) | {OLD_EMBEDDING}
    names |= set(NEAR_MISSES)
    names |= {n.upper() for n in names} | {n.title() for n in names}
    return sorted(names)


@pytest.mark.parametrize("name", _names())
def test_remap_matches_old(name):
    assert engine_kind.remap(name) == old_remap(name)


@pytest.mark.parametrize("name", _names())
def test_vision_type_matches_old(name):
    assert engine_kind.is_vision_type(name) == old_is_vision(name)


@pytest.mark.parametrize("name", _names())
def test_vision_arch_matches_old(name):
    assert engine_kind.is_vision_arch(name) == old_is_vision_arch(name)


@pytest.mark.parametrize("name", _names())
def test_diffusion_matches_old(name):
    assert engine_kind.is_diffusion_type(name) == old_is_diffusion(name)


@pytest.mark.parametrize("name", _names())
def test_assistant_matches_old(name):
    assert engine_kind.is_assistant_vlm(name) == old_is_assistant(name)


@pytest.mark.parametrize("name", _names())
def test_embedding_matches_old(name):
    assert engine_kind.is_embedding(name) == old_is_embedding(name)


@pytest.mark.parametrize("value", NON_STR)
def test_non_string_input(value):
    assert engine_kind.is_embedding(value) is False
    assert engine_kind.embedding_engine(value) is None
    assert old_is_embedding(value) is False
    assert engine_kind.is_diffusion_type(value) == old_is_diffusion(value)


def test_every_table_key_is_covered():
    assert set(OLD_REMAP) == set(engine_kind.MODEL_TYPE_REMAP)
    assert engine_kind.MODEL_TYPE_REMAP == OLD_REMAP
    assert engine_kind.VISION_TYPES == OLD_VISION
    assert engine_kind.VISION_ARCH_KEYWORDS == OLD_ARCH_KEYWORDS
    assert engine_kind.DIFFUSION_TYPES == OLD_DIFFUSION
    assert set(engine_kind.EMBEDDING_ENGINES) == {
        OLD_EMBEDDING,
        "bert",
        "roberta",
        "xlm-roberta",
        "xlm_roberta",
        "modernbert",
    }
    for model_type in ("bert", "roberta", "xlm-roberta", "xlm_roberta", "modernbert"):
        assert engine_kind.embedding_engine(model_type) == (
            "encoder_embedding_engine",
            "EncoderEmbeddingEngine",
        )


def test_embedding_engine_module_and_class():
    assert engine_kind.embedding_engine(OLD_EMBEDDING) == (
        "gemma_embedding_engine",
        "GemmaEmbeddingEngine",
    )


def test_model_manager_remap_is_the_table():
    from yunshu_engine import model_manager as mm

    assert mm._MODEL_TYPE_REMAP == OLD_REMAP


@pytest.mark.parametrize(
    "model_type, expected",
    [
        (OLD_EMBEDDING, True),
        ("Embedding_Gemma2", False),
        ("embedding_gemma", False),
        (None, False),
        ([OLD_EMBEDDING], False),
    ],
)
def test_embedding_spec_from_config_matches_old(tmp_path, model_type, expected):
    from yunshu_engine import model_manager as mm

    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    old = bool(model_type == OLD_EMBEDDING)
    assert old is expected
    assert (mm._embedding_engine_spec(str(tmp_path)) is not None) is expected


def test_embedding_spec_missing_or_bad_config(tmp_path):
    from yunshu_engine import model_manager as mm

    assert mm._embedding_engine_spec(str(tmp_path)) is None
    (tmp_path / "config.json").write_text("{not json")
    assert mm._embedding_engine_spec(str(tmp_path)) is None


def test_detect_embedding_gemma2_from_config(tmp_path):
    from yunshu_engine import model_manager as mm

    (tmp_path / "config.json").write_text(json.dumps({"model_type": OLD_EMBEDDING}))
    assert mm._detect_model_type(str(tmp_path)) == mm.ModelType.EMBEDDING


@pytest.mark.parametrize(
    "name",
    [
        "",
        "x",
        "my-image-model",
        "flux-dev",
        "z-image-turbo",
        "FLUX",
        "z_image",
        "image",
        "mageflux",
    ],
)
def test_image_name_hint_matches_the_old_inline_test(name: str) -> None:
    assert engine_kind.is_image_name(name) == (
        "image" in name or "flux" in name or "z-image" in name
    )
