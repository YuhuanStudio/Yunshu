"""Display name, developer and family of a model: derived from the id and config model_type, catalog override first."""

import json

import pytest

from yunshu_engine import model_identity, paths
from yunshu_engine.model_identity import (
    derive_display_name,
    developer_from_card,
    identity,
)


@pytest.mark.parametrize(
    ("model_id", "name"),
    [
        ("gemma-4-e2b-it-4bit", "Gemma 4 E2B IT"),
        ("gemma-4-e4b-it-bf16", "Gemma 4 E4B IT"),
        ("Qwen3.5-0.8B-MLX-bf16", "Qwen3.5 0.8B"),
        ("Qwen2.5-7B-Instruct-4bit", "Qwen2.5 7B Instruct"),
        ("Jundot/Qwen3.8-27B-oQ4e-mtp", "Qwen3.8 27B"),
        ("Qwen3-Embedding-0.6B", "Qwen3 Embedding 0.6B"),
        ("Kokoro-82M-bf16", "Kokoro 82M"),
        ("whisper-small-mlx", "Whisper Small"),
        ("Z-Image-Turbo-MLX-4bit", "Z-Image Turbo"),
        ("DeepSeek-V4-Flash-0731-oQ2e-mtp", "DeepSeek V4 Flash 0731"),
    ],
)
def test_display_name_drops_packaging_and_spells_the_name(model_id, name):
    assert derive_display_name(model_id) == name


def test_developer_and_family_come_from_config_model_type_then_name():
    assert identity("gemma-4-e2b-it-4bit", "gemma4") == {
        "display_name": "Gemma 4 E2B IT",
        "developer": "Google",
        "developer_hf_owner": "google",
        "family_name": "Gemma",
    }
    assert identity("Z-Image-Turbo-MLX-4bit")["developer"] == "Tongyi Lab (Alibaba)"
    assert identity("some-unknown-thing")["developer"] is None


def test_catalog_override_wins_and_is_case_insensitive(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "home", lambda: tmp_path)
    monkeypatch.setattr(model_identity, "_CATALOG", None)
    (tmp_path / "model_catalog.json").write_text(
        json.dumps(
            {"My-Finetune-4bit": {"display_name": "Acme Chat 1", "developer": "Acme"}}
        )
    )
    got = identity("my-finetune-4bit", "qwen3")
    assert (
        got["display_name"] == "Acme Chat 1"
        and got["developer"] == "Acme"
        and got["family_name"] == "Qwen"
    )


def _card(tmp_path, readme: str, name="m"):
    d = tmp_path / name
    d.mkdir()
    (d / "README.md").write_text(readme)
    return d


def test_developer_is_the_organisation_the_checkpoints_own_card_names(tmp_path):
    # Z-Image is Tongyi Lab (Alibaba), named by its base_model; it is not Z.ai / GLM.
    z = _card(
        tmp_path,
        "---\nlibrary_name: mlx\nbase_model: Tongyi-MAI/Z-Image-Turbo\n---\n# Z-Image\n",
        "z",
    )
    assert (
        identity("Z-Image-Turbo-MLX-4bit", None, z)["developer"]
        == "Tongyi Lab (Alibaba)"
    )
    # a conversion whose base_model is a training recipe: the "converted from" link names the developer
    k = _card(
        tmp_path,
        "---\nbase_model:\n- yl4579/StyleTTS2-LJSpeech\n---\nConverted from [`hexagrad/Kokoro-82M`]() with mlx-audio.\n",
        "k",
    )
    assert identity("Kokoro-82M-bf16", None, k)["developer"] == "Hexgrad"
    # a fine-tune of a Qwen architecture by another organisation is that organisation's model
    f = _card(tmp_path, "---\nbase_model: openjev/openjev\n---\n", "f")
    assert identity("openjev-MLX-4bit", "qwen3_5", f)["developer"] == "openjev"
    # re-hosters never count; no card and a generic architecture name nothing
    r = _card(tmp_path, "See https://huggingface.co/mlx-community/x\n", "r")
    assert developer_from_card(r) == (None, None)
    assert identity("ms-marco-MiniLM-L-6-v2", "bert")["developer"] is None


def test_inkling_is_named_and_attributed_to_thinking_machines(tmp_path):
    for model_id in (
        "thinkingmachines/Inkling-2-Mini",
        "Inkling-2-Mini-oQ4e-mtp",
        "mlx-community/Inkling-2-Mini-4bit",
    ):
        got = identity(model_id, "inkling2_loop")
        assert got["developer"] == "Thinking Machines"
        assert got["family_name"] == "Inkling"
    assert derive_display_name("thinkingmachines/Inkling-2-Mini") == "Inkling 2 Mini"
    # a conversion that names the original repo in its card is still Thinking Machines' model
    (tmp_path / "README.md").write_text(
        "---\nbase_model: thinkingmachines/Inkling-2-Mini\n---\n# conversion\n"
    )
    assert (
        identity("Inkling-2-Mini-4bit", "inkling2_loop", tmp_path)["developer"]
        == "Thinking Machines"
    )


def test_developer_hf_owner_skips_rehosts(tmp_path):
    from yunshu_engine.model_identity import developer_hf_owner

    (tmp_path / "README.md").write_text("---\nbase_model: Qwen/Qwen3-8B\n---\n")
    assert developer_hf_owner("mlx-community/Qwen3-8B-4bit", tmp_path) == "Qwen"
    assert developer_hf_owner("unsloth/model") is None
    assert developer_hf_owner("lmstudio-community/model") is None
    assert developer_hf_owner("Qwen/model") == "Qwen"


def test_identity_owner_falls_back_to_the_developer_name():
    from yunshu_engine.model_identity import identity

    # Flat model ids carry no owner: the developer's Hub organisation comes from the table, else its own name.
    assert identity("glm-5-4bit", "glm")["developer_hf_owner"] == "zai-org"
    assert identity("whisper-large-v3", "whisper")["developer_hf_owner"] == "openai"
    assert identity("mystery-model")["developer_hf_owner"] is None


def test_a_converter_architecture_does_not_rename_the_model(tmp_path):
    # MiniCPM5-2B ships model_type "llama" because that is what the converter exported; its card names
    # openbmb/MiniCPM5-2B. The architecture must not make it Meta's Llama.
    d = _card(
        tmp_path, "---\nbase_model: openbmb/MiniCPM5-2B\n---\n", "MiniCPM5-2B-mlx-4Bit"
    )
    got = identity("mlx-community/MiniCPM5-2B-mlx-4Bit", "llama", d)
    assert (got["developer"], got["family_name"]) == ("OpenBMB", "MiniCPM")
    assert got["developer_hf_owner"] == "openbmb"
    # The same family by model_type, and the plain name path for the vision checkpoints.
    assert identity("MiniCPM-V-4.7-1B-4bit", "minicpmv4_7")["family_name"] == "MiniCPM"
    assert identity("MiniCPM-V-4.6-4bit", "minicpmv4_6")["developer"] == "OpenBMB"
    # A card that names no known family leaves the architecture's family alone.
    d2 = _card(tmp_path, "---\nbase_model: someone/Thing-8B\n---\n", "thing-4bit")
    assert identity("thing-4bit", "llama", d2)["family_name"] == "Llama"


def test_minicpm_o_carries_its_own_name_version_and_maker(tmp_path):
    """The model page called MiniCPM-o 5.5 "MiniCPM O 5 5" by Qwen: the text model inside is a Qwen architecture, and the
    card has no base_model and its own links behind the first 6000 characters."""
    card = tmp_path / "MiniCPM-o-5_5-4bit"
    card.mkdir()
    (card / "README.md").write_text(
        "---\nlicense: apache-2.0\n---\n"
        + "Compared with https://huggingface.co/Qwen/Qwen3.5-35B-A3B. "
        + "x" * 9000
        + " https://huggingface.co/openbmb/MiniCPM-o-5_5"
    )
    for model_type in ("minicpmo5_5", "qwen3_5_moe_text", None):
        got = identity("MiniCPM-o-5_5-4bit", model_type, card)
        assert got["display_name"] == "MiniCPM-o 5.5"
        assert (
            got["developer"]
            == got["developer_hf_owner"].replace("openbmb", "OpenBMB")
            == "OpenBMB"
        )


def test_an_underscore_between_two_digits_is_a_version_and_nothing_else_changes():
    assert derive_display_name("MiniCPM-V-4_6-4bit") == "MiniCPM-V 4.6"
    assert derive_display_name("MiniCPM-OCR-4bit") == "MiniCPM OCR"
    assert derive_display_name("Qwen3.8-27B-oQ4e-mtp") == "Qwen3.8 27B"
    assert derive_display_name("some_model_2025_11") == "Some Model 2025 11"


@pytest.mark.parametrize(
    "folder,bits,name",
    [
        ("drama-3-4", 4, "Drama 3"),
        ("realtime1-mini-atd-8", 8, "realtime1 Mini Atd"),
        ("drama-3-4", 8, "Drama 3 4"),
        ("Phi-4", 4, "Phi 4"),
    ],
)
def test_a_last_number_that_is_the_weights_width_is_not_the_name(
    tmp_path, folder, bits, name
):
    path = tmp_path / folder
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"quantization": {"bits": bits}}))
    assert identity(folder, model_path=path)["display_name"] == name


@pytest.mark.parametrize(
    "folder,family,name",
    [
        ("flux2-klein-4b-mflux-q4", "flux2-klein-4b", "FLUX.2 klein 4B"),
        ("SeedVR2_comfyUI", "seedvr2-3b", "SeedVR2 3B"),
        ("my-klein-finetune", "flux2-klein-4b", "My Klein Finetune"),
    ],
)
def test_a_picture_model_is_called_what_its_maker_calls_it(
    tmp_path, folder, family, name
):
    path = tmp_path / folder
    path.mkdir()
    (path / "model_index.json").write_text(
        '{"yunshu_image_family": "%s"}' % family
    )
    assert identity(folder, model_path=path)["display_name"] == name
