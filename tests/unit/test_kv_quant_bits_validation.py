"""KV precision of a text checkpoint's decode rows: the value from YUNSHU_KV_PRECISION or model_settings.json ``kv_precision``
is validated (bf16, int8, auto, q2, q3, q4) and an explicit ``bf16`` beats the model file, so an unsupported value is a load
error, never a 500 on the first request that reaches the quantization threshold. One setting: there is no separate
quantization-bits setting."""

from __future__ import annotations

import json

import pytest

from yunshu_engine.engine import Engine


def _model_dir(tmp_path, value):
    if value is not None:
        (tmp_path / "model_settings.json").write_text(
            json.dumps({"kv_precision": value})
        )
    return tmp_path


@pytest.mark.parametrize("value", ["q2", "q3", "q4", "int8", "auto"])
def test_valid_values_from_model_settings_apply(monkeypatch, tmp_path, value):
    monkeypatch.delenv("YUNSHU_KV_PRECISION", raising=False)
    assert Engine._text_kv_format(_model_dir(tmp_path, value)) == value


def test_invalid_values_from_model_settings_are_a_load_error(monkeypatch, tmp_path):
    monkeypatch.delenv("YUNSHU_KV_PRECISION", raising=False)
    with pytest.raises(RuntimeError, match="unsupported KV quantization"):
        Engine._text_kv_format(_model_dir(tmp_path, "q5"))


def test_no_setting_is_lossless(monkeypatch, tmp_path):
    monkeypatch.delenv("YUNSHU_KV_PRECISION", raising=False)
    assert Engine._text_kv_format(_model_dir(tmp_path, None)) == "bf16"


def test_explicit_bf16_beats_model_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_KV_PRECISION", "bf16")
    assert Engine._text_kv_format(_model_dir(tmp_path, "q4")) == "bf16"


def test_the_global_setting_wins_over_model_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_KV_PRECISION", "int8")
    assert Engine._text_kv_format(_model_dir(tmp_path, "q4")) == "int8"


def test_there_is_one_kv_setting():
    from yunshu_engine import settings

    assert "YUNSHU_KV_QUANT_BITS" not in settings.REGISTRY
    assert settings.REGISTRY["YUNSHU_KV_PRECISION"].choices == (
        "bf16",
        "int8",
        "auto",
        "q2",
        "q3",
        "q4",
    )


def test_model_settings_apply_overrides_and_export():
    from yunshu_engine.model_settings import ModelSettings

    s = ModelSettings()
    assert s.apply_overrides(
        {
            "moe_top_k": "4",
            "enable_thinking": 0,
            "kv_precision": "q4",
            "quantize": "8",
        }
    ) == [
        "moe_top_k",
        "enable_thinking",
        "kv_precision",
        "quantize",
    ]
    assert s.moe_top_k == 4 and s.enable_thinking is False and s.kv_precision == "q4"
    assert s.quantize == 8
    # a field left at its unset sentinel (0 = the checkpoint's own) is not exported
    assert ModelSettings().to_dict() == {}
    assert s.to_dict() == {
        "moe_top_k": 4,
        "kv_precision": "q4",
        "enable_thinking": False,
        "quantize": 8,
    }


def test_a_spelled_out_enable_thinking_is_read_as_it_is_written():
    """``bool()`` of the value is the trap: ``bool("false")`` is True, so a file that spells the
    setting the way a shell spells it turned thinking ON — the opposite of what it says."""
    from yunshu_engine.model_settings import ModelSettings

    off, on = ModelSettings(), ModelSettings(enable_thinking=True)
    assert off.apply_overrides({"enable_thinking": "false"}) == ["enable_thinking"]
    assert off.enable_thinking is False
    assert on.apply_overrides({"enable_thinking": "TRUE"}) == ["enable_thinking"]
    assert on.enable_thinking is True


def test_a_value_that_is_not_a_boolean_is_refused_not_guessed(caplog):
    """Same rule as an unknown key: a value that means nothing is logged and leaves the field
    alone, instead of becoming ``True``."""
    import logging

    from yunshu_engine.model_settings import ModelSettings

    s = ModelSettings(enable_thinking=True)
    with caplog.at_level(logging.WARNING):
        changed = s.apply_overrides({"enable_thinking": "maybe"})
    assert changed == [] and s.enable_thinking is True
    assert "enable_thinking" in caplog.text


def test_model_settings_carries_only_fields_the_engine_reads(tmp_path, caplog):
    import json
    import logging

    from yunshu_engine.model_settings import ModelSettings, load_model_settings

    assert set(ModelSettings.__dataclass_fields__) == {
        "kv_precision",
        "enable_thinking",
        "moe_top_k",
        "quantize",
    }
    (tmp_path / "model_settings.json").write_text(
        json.dumps({"use_fast_path": False, "moe_top_k": 4})
    )
    with caplog.at_level(logging.WARNING):
        s = load_model_settings(str(tmp_path), "m")
    assert s.moe_top_k == 4 and "unknown key 'use_fast_path'" in caplog.text
