"""KV quantization of a text checkpoint's decode rows: the bit width from YUNSHU_KV_QUANT_BITS or
model_settings.json is validated (2, 3, 4, 8 or auto) and an explicit ``off`` beats the model file, so an
unsupported width is a load error, never a 500 on the first request that reaches the quantization threshold."""

from __future__ import annotations

import json

import pytest

from yunshu_engine.vlm_engine import VLMEngine


def _model_dir(tmp_path, bits):
    if bits is not None:
        (tmp_path / "model_settings.json").write_text(
            json.dumps({"kv_cache_quant_bits": bits})
        )
    return tmp_path


@pytest.mark.parametrize(
    "bits,expected", [(2, "q2"), (3, "q3"), (4, "q4"), (8, "int8")]
)
def test_valid_bits_from_model_settings_apply(monkeypatch, tmp_path, bits, expected):
    monkeypatch.delenv("YUNSHU_KV_QUANT_BITS", raising=False)
    assert VLMEngine._text_kv_format(_model_dir(tmp_path, bits)) == expected


def test_invalid_bits_from_model_settings_are_a_load_error(monkeypatch, tmp_path):
    monkeypatch.delenv("YUNSHU_KV_QUANT_BITS", raising=False)
    with pytest.raises(RuntimeError, match="unsupported KV quantization"):
        VLMEngine._text_kv_format(_model_dir(tmp_path, 5))


def test_no_setting_is_lossless(monkeypatch, tmp_path):
    monkeypatch.delenv("YUNSHU_KV_QUANT_BITS", raising=False)
    assert VLMEngine._text_kv_format(_model_dir(tmp_path, None)) == "bf16"


def test_every_hardware_tier_is_lossless_kv():
    from yunshu_engine.utils.hardware import HardwareInfo, compute_adaptive_defaults

    for gb in (8.0, 16.0, 36.0, 64.0):
        hw = HardwareInfo(
            chip_name="Apple M1",
            total_memory_gb=gb,
            max_working_set_bytes=int(gb * 0.7 * 1024**3),
        )
        assert "kv_cache_quant_bits" not in compute_adaptive_defaults(hw), gb


def test_explicit_off_beats_model_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("YUNSHU_KV_QUANT_BITS", "off")
    assert VLMEngine._text_kv_format(_model_dir(tmp_path, 4)) == "bf16"


def test_model_settings_still_applies_when_env_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("YUNSHU_KV_QUANT_BITS", raising=False)
    assert VLMEngine._text_kv_format(_model_dir(tmp_path, 4)) == "q4"
