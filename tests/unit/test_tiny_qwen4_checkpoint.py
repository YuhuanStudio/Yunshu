"""Check the actual small Qwen4 checkpoint when the model is available."""

import json
import os
from pathlib import Path

import pytest

from yunshu_verify import paths
from yunshu_verify.tinyckpt import read_headers


def test_qwen4_tiny_retains_model_and_mtp_layout():
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / "qwen4_moe"
    if not (model / "model.safetensors").is_file():
        pytest.skip("tiny/qwen4_moe is not installed")
    config = json.loads((model / "config.json").read_text())
    headers = read_headers(model)
    assert config["model_type"] == "qwen4_moe"
    assert config["text_config"]["num_hidden_layers"] == 8
    assert any(key.startswith("mtp.") for key in headers)
    assert any(".layers.7." in key for key in headers)
    assert not any(".layers.8." in key for key in headers if not key.startswith("mtp."))


def test_small_qwen4_tiny_is_small_and_routes_valid_experts():
    from yunshu_verify.tinyckpt import PROFILES

    profile = PROFILES["qwen4_moe_small"]
    assert profile["builder"] == "header"
    assert profile["text"]["num_hidden_layers"] >= 8
    # every routed expert is available to the top-k router
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / "qwen4_moe_small"
    if not (model / "model.safetensors").is_file():
        pytest.skip("tiny/qwen4_moe_small is not installed")
    text = json.loads((model / "config.json").read_text())["text_config"]
    assert text["num_experts"] >= max(
        32, text["num_experts_per_tok"]
    )  # the router top-k kernel's lane count
    assert text["num_hidden_layers"] >= 8
    assert (model / "model.safetensors").stat().st_size < 600 * 2**20
    assert any(key.startswith("mtp.") for key in read_headers(model))


def test_small_qwen4_header_shapes_match_the_installed_checkpoint():
    """The narrowing rule reproduces the shapes of the small checkpoint built earlier from the same real header."""
    import glob

    from yunshu_verify.tinyckpt import (
        PROFILES,
        narrow_headers,
        read_headers,
        tiny_shape,
    )

    profile = PROFILES["qwen4_moe_small"]
    src = Path(profile["source"])
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    ref = root / "tiny" / "qwen4_moe_small"
    if not src.is_dir() or not glob.glob(str(ref / "*.safetensors")):
        pytest.skip("the real Qwen4 header or the small tiny is not installed")
    real = read_headers(src)
    cfg = json.loads((src / "config.json").read_text())
    quant = cfg["quantization"]

    def group_of(module):
        entry = quant.get(module)
        return int((entry if isinstance(entry, dict) else quant).get("group_size", 64))

    have = read_headers(ref)
    kept = {
        k: (dt, tiny_shape(k, sh, 256, profile["text"]["num_experts"]))
        for k, (dt, sh) in real.items()
        if k in have
    }
    got = narrow_headers(kept, profile["narrow"], group_of)
    bad = {k: (got[k], have[k][1]) for k in have if got[k] != have[k][1]}
    assert not bad, list(bad.items())[:5]


def test_ngram_shards_beyond_the_tiny_part_count_are_dropped():
    from yunshu_verify.tinyckpt import _beyond_ngram_parts

    key = "language_model.model.layers.2.ple.ple_embedding.ngram_embedding.shards.%d.weight"
    assert not _beyond_ngram_parts(key % 3, 4)
    assert _beyond_ngram_parts(key % 4, 4)
    assert not _beyond_ngram_parts(key % 99, None)
    assert not _beyond_ngram_parts("language_model.lm_head.weight", 4)
