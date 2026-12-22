from yunshu_verify.tinyarch.cohere_asr import tiny_config


def test_cohere_tiny_config_preserves_source_and_cross_attention_dimensions():
    source = {
        "encoder_config": {"hidden_size": 1280},
        "decoder_config": {"hidden_size": 1024},
        "alignment_head_config": {"word_boundary_layer": 24},
    }
    tiny = tiny_config(source)
    assert source["encoder_config"]["hidden_size"] == 1280
    assert tiny["encoder_config"]["num_hidden_layers"] == 2
    assert (
        tiny["decoder_config"]["encoder_hidden_size"]
        == tiny["encoder_config"]["hidden_size"]
    )
    assert (
        tiny["decoder_config"]["head_dim"]
        * tiny["decoder_config"]["num_attention_heads"]
        == tiny["decoder_config"]["hidden_size"]
    )
    assert (
        tiny["alignment_head_config"]["word_boundary_layer"]
        < tiny["encoder_config"]["num_hidden_layers"]
    )


def test_cohere_tiny_checkpoint_has_encoder_and_decoder():
    import json
    import os
    from pathlib import Path

    import pytest

    from yunshu_verify import paths
    from yunshu_verify.tinyckpt import read_headers

    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    model = root / "tiny" / "cohere_asr"
    if not (model / "model.safetensors").is_file():
        pytest.skip("tiny/cohere_asr is not installed")
    cfg = json.loads((model / "config.json").read_text())
    headers = read_headers(model)
    assert cfg["model_type"] == "cohere_asr_v2"
    assert any(k.startswith("model.encoder.layers.1.") for k in headers)
    assert any(k.startswith("model.decoder.layers.1.") for k in headers)
    assert (model / "tokenizer.json").is_file()
