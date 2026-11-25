"""setting YUNSHU_QUANT_CONFIG made model load fail entirely. The loader did
kwargs["quantization"] = <str> and passed it to mlx_lm.utils.load, which has NO
`quantization` parameter (path/tokenizer_config/model_config/adapter_path/lazy/
return_config/revision) → TypeError → the engine's start() crashed (the except only caught
ValueError). It was even marked ✅-fixed in an audit doc. Now the env is parsed into a
quantization dict and passed via the valid `model_config` mechanism, with a defensive
TypeError guard that retries a clean load."""

from __future__ import annotations

import inspect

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


def test_load_passes_model_config_not_quantization_kwarg(monkeypatch, tmp_path):
    # the loader must use the valid mlx-lm `model_config` mechanism, never the bogus
    # `quantization=` kwarg that caused the TypeError.
    import mlx_lm.utils as mlx_utils

    from yunshu_engine.round_driver import textlm

    calls = []

    def fake_load_model(path, **kwargs):
        calls.append(kwargs)
        return object(), {}

    monkeypatch.setattr(mlx_utils, "load_model", fake_load_model)
    monkeypatch.setattr(textlm, "TextModelAdapter", lambda model: model)
    q = {"bits": 4, "group_size": 32}
    textlm.load_text_model(tmp_path, quantization=q)
    textlm.load_text_model(tmp_path)
    assert "quantization" not in calls[0]
    assert calls[0]["model_config"] == {"quantization": q}
    assert calls[1]["model_config"] == {}


def test_mlx_lm_load_has_no_quantization_param():
    # pin the contract this fix depends on: load() accepts model_config, not quantization
    from mlx_lm.utils import load

    params = set(inspect.signature(load).parameters)
    assert "model_config" in params
    assert "quantization" not in params
