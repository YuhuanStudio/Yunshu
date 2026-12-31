"""Modalities come from a checkpoint's parts; the kind follows from them (the model page called MiniCPM-o 5.5 a vision model)."""

import json
import struct

import pytest

from yunshu_engine.arch.formats import engine_kind, senses
from yunshu_engine.capability_contract import unsupported
from yunshu_engine.model_card import build_model_card
from yunshu_engine.model_manager import ModelType, _detect_model_type

EYES = {"vision_config": {"d": 1}}
CPM_O = {
    "model_type": "minicpmo5_5",
    **EYES,
    "audio_config": {"d": 1},
    "tts_config": {"d": 1},
    "audio_token_id": 7,
    "video_token_id": 8,
    "duplex_slot_protocol": True,
    "text_config": {"model_type": "qwen3_5_moe_text"},
}
QWEN_OMNI = {
    "model_type": "qwen3_omni_moe",
    "thinker_config": {
        **EYES,
        "audio_config": {"d": 1},
        "video_token_id": 3,
        "audio_token_id": 4,
    },
    "talker_config": {"d": 1},
}
GEMMA = {
    "model_type": "gemma4",
    **EYES,
    "audio_config": {"d": 1},
    "audio_token_id": 5,
    "video_token_id": 6,
}
NEMOTRON = {
    "model_type": "NemotronH_Nano_Omni_Reasoning_V3",
    **EYES,
    "sound_config": {"d": 1},
    "video_context_token_id": 2,
}
ALL_IN = ("text", "image", "audio", "video")


@pytest.mark.parametrize(
    ("config", "inputs", "outputs", "duplex", "omni"),
    [
        (CPM_O, ALL_IN, ("text", "audio"), True, True),
        (QWEN_OMNI, ALL_IN, ("text", "audio"), False, True),
        (GEMMA, ALL_IN, ("text",), False, False),
        (NEMOTRON, ALL_IN, ("text",), False, True),
        (
            {"model_type": "qwen3_vl", **EYES},
            ("text", "image"),
            ("text",),
            False,
            False,
        ),
        ({"model_type": "llama"}, ("text",), ("text",), False, False),
        # a part switched off or empty is not there
        (
            {**GEMMA, "audio_config": None, "tts_config": {}},
            ("text", "image", "video"),
            ("text",),
            False,
            False,
        ),
    ],
)
def test_the_parts_of_a_checkpoint_say_what_it_can_do(
    config, inputs, outputs, duplex, omni
):
    has = senses.of(config)
    assert (has.inputs, has.outputs, has.full_duplex) == (inputs, outputs, duplex)
    assert engine_kind.is_omni_config(config) is omni


def test_what_the_engine_serves_is_said_apart_from_what_the_checkpoint_holds():
    assert senses.of(QWEN_OMNI).missing() == []
    has = senses.of(CPM_O)
    assert has.served_inputs == ALL_IN and has.served_outputs == ("text",)
    assert has.missing() == ["audio output", "full duplex"]
    # ears whose place in a prompt nobody names cannot be fed
    assert senses.of({**EYES, "audio_config": {"d": 1}}).missing() == ["audio input"]


def _card(tmp_path, config):
    d = tmp_path / "MiniCPM-o-5_5-4bit"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(config))
    (d / "model.safetensors").write_bytes(b"0")
    return build_model_card(d)


def test_the_card_of_an_omni_whose_voice_is_not_served_yet(tmp_path):
    card = _card(tmp_path, CPM_O)
    assert card.kind == "omni"
    assert card.checkpoint_modalities == {
        "input": list(ALL_IN),
        "output": ["text", "audio"],
        "full_duplex": True,
        "duplex_captions": False,
        "not_served": ["audio output", "full duplex"],
    }
    # a request is held to what is served: no speech route, and speech asked of it is refused by name
    assert card.output_modalities == ["text"]
    assert "/v1/omni/speech/stream" not in card.api["endpoints"]
    assert any(
        "audio output" in w
        for w in unsupported(card, {"modalities": ["text", "audio"]})
    )


def test_an_architecture_nobody_here_knows_is_said_before_a_load(tmp_path):
    card = _card(tmp_path, {**CPM_O, "model_type": "nobody_knows_this"})
    assert card.support["tier"] == "not_supported"
    assert "nobody_knows_this" in card.support["label"]


def _checkpoint(path, config=None, **files):
    path.mkdir()
    header = json.dumps(
        {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode()
    (path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + b"\0" * 4
    )
    if config is not None:
        (path / "config.json").write_text(json.dumps(config))
    for name, text in files.items():
        (path / name.replace("_json", ".json").replace("_jinja", ".jinja")).write_text(
            text
        )
    return str(path)


@pytest.mark.parametrize("converted", [False, True])
def test_a_turn_detector_hears_and_is_a_part_not_a_chat_model(tmp_path, converted):
    if converted:
        path = _checkpoint(tmp_path / "atd-4", yunshu_atd_json="{}")
    else:
        config = {"model_type": "fish_atd", "turn_detection": {"max_chunks": 1}}
        path = _checkpoint(tmp_path / "atd", config)
    assert _detect_model_type(path) == ModelType.ENCODER
    card = build_model_card(path)
    assert card.kind == "encoder"
    assert (card.input_modalities, card.output_modalities) == (["audio"], [])


def test_the_status_row_keeps_the_kind_of_the_card(tmp_path, monkeypatch):
    """The console reads it there: the first deployment had popped it, and MiniCPM-o 5.5 was a vision model again."""
    from types import SimpleNamespace

    from yunshu_engine.model_manager import ModelType
    from yunshu_gateway.routers.yunshu import snapshot

    d = tmp_path / "MiniCPM-o-5_5-4bit"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(CPM_O))
    (d / "model.safetensors").write_bytes(b"0")
    entry = SimpleNamespace(
        model_id=d.name,
        model_path=str(d),
        model_type=ModelType.VLM,
        engine=None,
        is_loaded=False,
        is_loading=False,
        is_pinned=False,
        waits_for=None,
        estimated_bytes=1,
        last_access=0,
        load_error=None,
    )
    manager = SimpleNamespace(
        list_entries=lambda: [entry],
        effective_keep_alive=lambda e: None,
        expires_in=lambda e: None,
    )
    monkeypatch.setattr(snapshot.model_offer, "kept_card", lambda *a: None)
    [row] = snapshot._models(SimpleNamespace(model_manager=manager))
    assert (row["kind"], row["card_kind"]) == ("vlm", "omni")
    assert row["checkpoint_modalities"]["full_duplex"] is True


def test_minicpm_o_speaks_once_its_voice_files_are_there():
    assert senses.of(CPM_O).missing() == ["audio output", "full duplex"]
    ready = senses.of({**CPM_O, "yunshu_speech": {"flow": "voice/x/flow.safetensors"}})
    assert ready.served_outputs == ("text", "audio")
    assert ready.served_full_duplex and ready.missing() == []
