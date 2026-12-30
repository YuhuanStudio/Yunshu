"""What a card says of a checkpoint's origin, width and precision, against files written here."""

import json
import struct

import numpy as np

from yunshu_engine import model_card, model_origin
from yunshu_engine.arch.formats import engine_kind
from yunshu_engine.context_limit import from_config
from yunshu_engine.model_card import build_model_card, readme_summary, reasoning_levels
from yunshu_engine.model_identity import identity
from yunshu_engine.model_manager import ModelType, _detect_model_type


def _weights(path, tensors):
    """A safetensors file with these ``{name: (dtype, shape)}`` headers and zero bytes."""
    size = {"U32": 4, "BF16": 2, "F32": 4, "U8": 1}
    head, at = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = int(np.prod(shape)) * size[dtype]
        head[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [at, at + n],
        }
        at += n
    raw = json.dumps(head).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * at)


def _packed(name, rows, cols, bits, group=64, scales="BF16"):
    return {
        f"{name}.weight": ("U32", (rows, cols * bits // 32)),
        f"{name}.scales": (scales, (rows, cols // group)),
        f"{name}.biases": ("BF16", (rows, cols // group)),
    }


def test_a_mixed_build_counts_every_layer_at_its_own_width(tmp_path):
    """The config's per-layer widths never reached the count: every 8-bit layer of a 4-bit build counted twice."""
    m = tmp_path / "Some-4bit"
    _weights(
        m / "model.safetensors",
        {
            **_packed("a", 8, 256, 4),
            **_packed("b", 8, 256, 8),
            "norm.weight": ("BF16", (256,)),
        },
    )
    (m / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "quantization": {
                    "bits": 4,
                    "group_size": 64,
                    "b": {"bits": 8, "group_size": 64},
                },
            }
        )
    )
    card = build_model_card(m)
    assert card.parameters == 2 * 8 * 256 + 256
    assert card.quantization["weights_by_bits"] == {"4": 2048, "8": 2048}
    assert card.dtype == "bf16"


def test_a_width_the_config_does_not_state_is_read_from_the_shapes(tmp_path):
    m = tmp_path / "Pic-mflux"
    for part in ("vae", "text_encoder", "tokenizer"):
        (m / part).mkdir(parents=True)
    _weights(m / "transformer" / "0.safetensors", _packed("x", 4, 512, 8))
    card = build_model_card(m)
    assert card.kind == "image" and card.display_name == "Pic"
    assert card.quantization["bits"] == 8 and card.parameters == 4 * 512


def test_mxfp_and_lookup_tables(tmp_path):
    mxfp = {
        "w": {"dtype": "U32", "shape": [2, 32]},
        "w.scales": {"dtype": "U8", "shape": [2, 8]},
    }
    assert model_origin.packed_bits(mxfp["w"], mxfp["w.scales"]) == 4
    m = tmp_path / "Q"
    table = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0"
    _weights(
        m / "model.safetensors",
        {**_packed("a", 8, 256, 4), **_packed(table, 1000, 256, 2)},
    )
    (m / "config.json").write_text(
        json.dumps(
            {"model_type": "llama", "quantization": {"bits": 4, "group_size": 64}}
        )
    )
    assert build_model_card(m).parameters == 8 * 256


def test_whispers_npz_has_a_size(tmp_path):
    np.savez(
        tmp_path / "weights.npz",
        a=np.zeros((3, 5), np.float16),
        b=np.zeros(7, np.float16),
    )
    head = model_origin.npz_header(tmp_path / "weights.npz")
    assert head["a"] == {"shape": [3, 5], "dtype": "F16"}
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "whisper", "n_text_ctx": 448})
    )
    card = build_model_card(tmp_path)
    assert card.parameters == 22 and card.dtype == "fp16"


def test_the_origin_is_what_the_card_states_and_nothing_else(tmp_path):
    (tmp_path / "README.md").write_text(
        "---\nlicense: other\nlicense_name: qwen-research\nlicense_link: LICENSE\nbase_model:\n- Qwen/Qwen-Image-2.1\nlanguage:\n- en\n- no\n---\n# X\n"
    )
    (tmp_path / "LICENSE").write_text("x")
    assert model_origin.origin(tmp_path) == {
        "license": "other",
        "license_name": "qwen-research",
        "license_link": "LICENSE",
        "license_file": "LICENSE",
        "base_model": ["Qwen/Qwen-Image-2.1"],
        "languages": ["en", "no"],
    }
    empty = tmp_path / "empty"
    empty.mkdir()
    assert not any(model_origin.origin(empty).values())
    (empty / "README.md").write_text("---\n: [broken\n---\n")
    assert not any(model_origin.origin(empty).values())


def test_kinds_that_were_listed_as_chat_models(tmp_path):
    vox = tmp_path / "VoxCPM1.5-bf16"
    vox.mkdir()
    (vox / "config.json").write_text(
        json.dumps(
            {
                "architecture": "voxcpm",
                "lm_config": {},
                "dit_config": {},
                "audio_vae_config": {},
            }
        )
    )
    assert _detect_model_type(str(vox)) is ModelType.TTS
    sdxl = tmp_path / "stable-diffusion-xl-base-1.0"
    for part in ("unet", "vae", "text_encoder"):
        (sdxl / part).mkdir(parents=True)
    assert _detect_model_type(str(sdxl)) is ModelType.IMAGE_GEN


def test_reasoning_that_the_card_denied():
    harmony = """{%- if reasoning_effort is not defined %}{%- set reasoning_effort = "medium" %}{% endif %}<|channel|>analysis<|message|>"""
    assert reasoning_levels(harmony) == (["low", "medium", "high"], "medium")
    inkling = """{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "max": 0.99} -%}"""
    assert reasoning_levels(inkling)[0] == ["low", "max"]
    assert reasoning_levels("{{ messages }}") == ([], None)


def test_a_drafters_maker_is_not_the_maker_of_its_target(tmp_path):
    d = tmp_path / "RadixArk-Qwen4-35B-A3B-Dflash2"
    d.mkdir()
    (d / "README.md").write_text("---\nbase_model: Qwen/Qwen4-35B-A3B\n---\n")
    assert identity(d.name, "qwen3", d)["developer"] == "RadixArk"


def test_a_roberta_window_leaves_out_the_padding_rows():
    assert (
        from_config(
            {
                "model_type": "xlm-roberta",
                "max_position_embeddings": 8194,
                "pad_token_id": 1,
            }
        )[0]
        == 8192
    )
    assert (
        from_config(
            {"model_type": "bert", "max_position_embeddings": 512, "pad_token_id": 0}
        )[0]
        == 512
    )


def test_a_description_says_what_the_model_is(tmp_path):
    (tmp_path / "README.md").write_text(
        "# X\n\nThis model was quantized using oQ mixed-precision quantization.\n\nThe effective average is 4.915 bits per weight for the language model.\n\n"
        "Requires a newer version of the app than the one you have.\n\nX is a speech model with two voices and one language.\n"
    )
    assert (
        readme_summary(tmp_path, hub_cache=tmp_path / "hub")
        == "X is a speech model with two voices and one language."
    )


def test_loose_weights_are_a_part_and_a_voice_model_as_published_speaks(tmp_path):
    lora = tmp_path / "loras"
    _weights(lora / "a.safetensors", {"w": ("F32", (2,))})
    assert build_model_card(str(lora)).kind == "encoder"
    rule = engine_kind.audio_kind_from_config
    assert rule("fish_omni", {"audio_decoder_config": {"x": 1}}, "drama-3") == "TTS"
    assert rule("fish_omni", {"audio_decoder_config": None}, "thinker") is None


def test_a_model_that_clones_a_voice_takes_a_recording(tmp_path, monkeypatch):
    path = tmp_path / "Some-TTS"
    _weights(path / "model.safetensors", {"w": ("F32", (2,))})
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_tts"}))
    for takes, inputs in (({"ref_audio": {}}, ["text", "audio"]), ({}, ["text"])):
        monkeypatch.setattr(model_card, "request_parameters", lambda *a, t=takes: t)
        model_card._STATIC_CACHE.clear()
        assert build_model_card(str(path)).input_modalities == inputs


def test_a_card_says_whether_lookup_tables_are_left_out_of_its_count(tmp_path):
    for name, weights, tables in (
        ("Plain", {"a.weight": ("F32", (4,))}, False),
        (
            "Tabled",
            {"a.weight": ("F32", (4,)), "m.ngram_embedding.weight": ("F32", (8,))},
            True,
        ),
    ):
        path = tmp_path / name
        _weights(path / "model.safetensors", weights)
        (path / "config.json").write_text(json.dumps({"model_type": "llama"}))
        assert build_model_card(str(path)).origin["lookup_tables"] is tables
