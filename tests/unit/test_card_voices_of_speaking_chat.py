"""A chat model that speaks names its voices on its card, the one place a client reads them."""

from pathlib import Path

from yunshu_engine.model_card import _audio


def test_the_voices_of_a_speaking_chat_model(tmp_path: Path):
    qwen = {"talker_config": {"speaker_id": {"chelsie": 1, "Aiden": 2}}}
    assert _audio("vlm", tmp_path, qwen)["voices"] == ["aiden", "chelsie"]
    minicpm = {
        "tts_config": {},
        "yunshu_speech": {"voices": {"default_female": "a", "default_male": "b"}},
    }
    got = _audio("vlm", tmp_path, minicpm)
    assert got == {
        "task": "spoken_answers",
        "voices": ["default_female", "default_male"],
    }
    assert _audio("vlm", tmp_path, {"vision_config": {}}) is None
    heard = _audio("vlm", tmp_path, {"model_type": "minicpmo5_5"})
    assert heard == {"video_sound": True}


def test_an_upscaler_offers_no_drawing_from_words(tmp_path: Path):
    from yunshu_engine.model_card import build_model_card

    for name in ("SeedVR2-3B-mflux-8bit", "Z-Image-Turbo-mflux-4bit"):
        for part in ("transformer", "vae", "text_encoder", "tokenizer"):
            (tmp_path / name / part).mkdir(parents=True)
            (tmp_path / name / part / "0.safetensors").write_text("x")
    upscaler = build_model_card(tmp_path / "SeedVR2-3B-mflux-8bit").api["endpoints"]
    painter = build_model_card(tmp_path / "Z-Image-Turbo-mflux-4bit").api["endpoints"]
    assert upscaler == ["/v1/images/edits"]
    assert "/v1/images/generations" in painter
