import json

from yunshu_engine.fish_notice import fish_audio_notice


def test_fish_notice_uses_model_type_and_checkpoint_notice(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "fish_drama3"}))
    (tmp_path / "NOTICE").write_text("Fish licence notice and conversion details")
    assert fish_audio_notice(tmp_path) == "Fish licence notice and conversion details"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "other"}))
    assert fish_audio_notice(tmp_path) is None


def test_fish_notice_falls_back_to_source_license(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "fish_drama3"}))
    (tmp_path / "LICENSE").write_text("Fish Audio Community License, Version 1.0")
    assert "Version 1.0. Copyright © 39 AI" in fish_audio_notice(tmp_path)


def test_converted_drama_checkpoint_is_tts_not_thinker():
    from yunshu_engine.arch.formats.engine_kind import kind_from_model_type

    assert kind_from_model_type("fish_drama3") == "TTS"
    # as published the type covers two models: mlx-audio listens with it, and one with an audio decoder speaks
    assert kind_from_model_type("fish_omni") == "ASR"


def test_the_converted_thinker_shows_the_notice(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "fish_thinker"}))
    (tmp_path / "NOTICE").write_text("These Fish Audio Materials are licensed")
    assert fish_audio_notice(tmp_path) == "These Fish Audio Materials are licensed"
