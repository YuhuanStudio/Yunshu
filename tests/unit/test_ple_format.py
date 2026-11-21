"""Qwen4-Exp PLE table layout (ple_format.detect) and the external-storage refusal of FP8 tables (ple_ssd), on
header-only fake packs (no MLX). The FP8 numerics are checked by the tiny-checkpoint run (python/yunshu_verify)."""

import json
import logging
import struct

import pytest

from yunshu_engine.arch.qwen4 import ple_format, ple_ssd

LAYER = "language_model.model.layers.2.ple.ple_embedding.ngram_embedding"
FP8_SHARD = f"{LAYER}.shard_0.weight"
FP8_SCALE = f"{LAYER}.weight_scale"
SHARD_W = f"{LAYER}.shards.0.weight"
SHARD_S = f"{LAYER}.shards.0.scales"
SHARD_B = f"{LAYER}.shards.0.biases"
DENSE = "language_model.model.layers.2.mlp.gate_proj.weight"


def test_fp8_layout_is_detected():
    dtypes = {FP8_SHARD: "uint8", FP8_SCALE: "bfloat16", DENSE: "bfloat16"}
    assert ple_format.detect(dtypes, {}) == ple_format.FP8


def test_fp8_layout_accepts_safetensors_and_mlx_dtype_spellings():
    dtypes = {FP8_SHARD: "U8", FP8_SCALE: "BF16"}
    assert ple_format.detect(dtypes, {}) == ple_format.FP8
    dtypes = {FP8_SHARD: "mlx.core.uint8", FP8_SCALE: "mlx.core.bfloat16"}
    assert ple_format.detect(dtypes, {}) == ple_format.FP8


def test_fp8_shards_without_a_scale_are_refused():
    # upstream would treat the bytes as a table with no scale: refuse rather than read raw FP8 codes
    with pytest.raises(ValueError, match="without a weight_scale"):
        ple_format.detect({FP8_SHARD: "U8"}, {})


def test_fp8_shards_must_be_uint8():
    with pytest.raises(ValueError, match="must be stored as uint8"):
        ple_format.detect({FP8_SHARD: "BF16", FP8_SCALE: "BF16"}, {})


def test_uint8_or_fp8_bytes_under_shards_names_are_refused():
    with pytest.raises(ValueError, match="not a supported layout"):
        ple_format.detect({SHARD_W: "U8", SHARD_S: "BF16"}, {})
    with pytest.raises(ValueError, match="not a supported layout"):
        ple_format.detect({SHARD_W: "F8_E4M3"}, {})


def test_mixed_fp8_and_shards_are_refused():
    dtypes = {FP8_SHARD: "U8", FP8_SCALE: "BF16", SHARD_W: "U32", SHARD_S: "BF16"}
    with pytest.raises(ValueError, match="mixes"):
        ple_format.detect(dtypes, {})


def test_affine_and_bf16_and_none_layouts():
    assert (
        ple_format.detect({SHARD_W: "U32", SHARD_S: "BF16", SHARD_B: "BF16"}, {})
        == ple_format.AFFINE
    )
    assert ple_format.detect({SHARD_W: "BF16"}, {}) == ple_format.BF16
    assert ple_format.detect({DENSE: "U32"}, {}) == ple_format.NONE


def test_declared_scheme_must_agree_with_the_tensors():
    fp8 = {FP8_SHARD: "U8", FP8_SCALE: "BF16"}
    assert ple_format.detect(fp8, {"ple_quant_scheme": "fp8"}) == ple_format.FP8
    assert (
        ple_format.detect(fp8, {"text_config": {"ple_quant_scheme": "FP8"}})
        == ple_format.FP8
    )
    with pytest.raises(ValueError, match="but the PLE tensors are fp8"):
        ple_format.detect(fp8, {"ple_quant_scheme": "bf16"})
    with pytest.raises(ValueError, match="unknown ple_quant_scheme"):
        ple_format.detect(fp8, {"ple_quant_scheme": "mxfp4-ish"})


def test_declared_scheme_without_a_table_is_ignored():
    assert (
        ple_format.detect({DENSE: "U32"}, {"ple_quant_scheme": "fp8"})
        == ple_format.NONE
    )


def test_fp8_layer_prefixes():
    assert ple_format.fp8_table_layers([FP8_SHARD, SHARD_W, DENSE]) == {LAYER}


def test_scheme_is_read_from_quantization_config():
    # the official FP8 pack declares "fp8_pertensor" inside quantization_config
    fp8 = {FP8_SHARD: "U8", FP8_SCALE: "BF16"}
    config = {"quantization_config": {"ple_quant_scheme": "fp8_pertensor", "bits": 4}}
    assert ple_format.detect(fp8, config) == ple_format.FP8
    assert ple_format.declared_scheme(config) == "fp8_pertensor"


def test_conflicting_scheme_declarations_raise():
    config = {
        "ple_quant_scheme": "fp8_pertensor",
        "quantization_config": {"ple_quant_scheme": "bf16"},
    }
    with pytest.raises(ValueError, match="conflicting ple_quant_scheme"):
        ple_format.declared_scheme(config)


@pytest.mark.parametrize("where", ["top", "quantization_config", "text_config"])
def test_unknown_scheme_raises_naming_the_value_even_without_a_table(where):
    config = {"ple_quant_scheme": "mxfp9"}
    if where == "quantization_config":
        config = {"quantization_config": config}
    elif where == "text_config":
        config = {"text_config": config}
    with pytest.raises(ValueError, match="unknown ple_quant_scheme 'mxfp9'"):
        ple_format.detect({DENSE: "BF16"}, config)


def test_fp8_scale_must_be_one_scalar_shared_by_the_table():
    fp8 = {FP8_SHARD: "U8", FP8_SCALE: "BF16"}
    for shape in ([], [1], [1, 1]):
        assert (
            ple_format.detect(fp8, {}, {FP8_SHARD: [4, 8], FP8_SCALE: shape})
            == ple_format.FP8
        )
    for shape in ([4], [2, 1]):
        with pytest.raises(ValueError, match="must be one scalar"):
            ple_format.detect(fp8, {}, {FP8_SHARD: [4, 8], FP8_SCALE: shape})


def test_ple_embedding_dtype_is_a_hint_only():
    fp8 = {FP8_SHARD: "U8", FP8_SCALE: "BF16"}
    # a hint that disagrees with the tensors neither changes the layout nor raises
    assert (
        ple_format.detect(fp8, {"text_config": {"ple_embedding_dtype": "bfloat16"}})
        == ple_format.FP8
    )
    bf16 = {SHARD_W: "BF16"}
    assert (
        ple_format.detect(bf16, {"text_config": {"ple_embedding_dtype": "fp8"}})
        == ple_format.BF16
    )


def _write_pack(path, tensors, config):
    """A pack whose header lists ``tensors`` (name -> dtype, shape); the payload is empty (headers only)."""
    names = {}
    for i, (name, dtype) in enumerate(tensors.items()):
        shard = f"model-{i:05d}.safetensors"
        header = {name: {"dtype": dtype, "shape": [1], "data_offsets": [0, 1]}}
        raw = json.dumps(header).encode()
        (path / shard).write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0")
        names[name] = shard
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": names})
    )
    (path / "config.json").write_text(json.dumps(config))
    return config


@pytest.fixture
def fp8_pack(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_PLE_STORAGE", raising=False)
    config = {
        "model_type": "qwen4_exp",
        "text_config": {"hidden_size": 8, "ple_quant_scheme": "fp8"},
    }
    _write_pack(tmp_path, {FP8_SHARD: "U8", FP8_SCALE: "BF16", DENSE: "BF16"}, config)
    return tmp_path, config


def test_auto_default_loads_an_fp8_table_to_memory_with_an_info_line(fp8_pack, caplog):
    # auto is the default: an FP8 pack must load (memory path), not fail, and say why in one INFO line
    path, config = fp8_pack
    with caplog.at_level(logging.INFO, logger="yunshu_engine.arch.qwen4.ple_ssd"):
        assert ple_ssd.external_ple(config, path) is False
    assert "ple_storage" not in config["text_config"]  # nothing was rewritten
    infos = [
        r
        for r in caplog.records
        if r.levelno == logging.INFO and "FP8" in r.getMessage()
    ]
    assert len(infos) == 1 and "YUNSHU_PLE_STORAGE=auto" in infos[0].getMessage()


def test_explicit_memory_loads_an_fp8_table_to_memory(fp8_pack, monkeypatch):
    monkeypatch.setenv("YUNSHU_PLE_STORAGE", "memory")
    path, config = fp8_pack
    assert ple_ssd.external_ple(config, path) is False
    assert "ple_storage" not in config["text_config"]


@pytest.mark.parametrize("setting", ["ssd", "ssd-rows"])
def test_explicit_external_storage_refuses_an_fp8_table(fp8_pack, monkeypatch, setting):
    monkeypatch.setenv("YUNSHU_PLE_STORAGE", setting)
    path, config = fp8_pack
    with pytest.raises(ValueError, match=f"YUNSHU_PLE_STORAGE={setting}"):
        ple_ssd.external_ple(config, path)
    assert "ple_storage" not in config["text_config"]  # nothing was rewritten


def test_external_ple_refuses_a_mismatched_declared_scheme(tmp_path, monkeypatch):
    monkeypatch.delenv("YUNSHU_PLE_STORAGE", raising=False)
    config = {"model_type": "qwen4_exp", "text_config": {"ple_quant_scheme": "bf16"}}
    _write_pack(tmp_path, {FP8_SHARD: "U8", FP8_SCALE: "BF16"}, config)
    with pytest.raises(ValueError, match="ple_quant_scheme"):
        ple_ssd.external_ple(config, tmp_path)


def test_packed_u32_shard_without_scales_is_affine_not_bf16():
    from yunshu_engine.arch.qwen4.ple_format import AFFINE, detect

    key = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"
    assert detect({key: "U32"}) == AFFINE
