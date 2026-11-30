"""YUNSHU_QUANT_CONFIG parses into a quantization dict (the engine's load path puts it in the checkpoint config)."""

from __future__ import annotations

from yunshu_engine.engine_policy import _parse_quant_config_env


def test_parse_json_dict():
    assert _parse_quant_config_env('{"bits":4,"group_size":32}') == {
        "bits": 4,
        "group_size": 32,
    }


def test_parse_bare_int():
    assert _parse_quant_config_env("8") == {"bits": 8, "group_size": 64}


def test_parse_compact_forms():
    assert _parse_quant_config_env("4,64") == {"bits": 4, "group_size": 64}
    assert _parse_quant_config_env("4:128") == {"bits": 4, "group_size": 128}


def test_parse_unparseable_returns_none():
    for bad in ("", "garbage", "true", "false", "[]", "{not json"):
        assert _parse_quant_config_env(bad) is None
