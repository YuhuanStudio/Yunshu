"""A tiny fish_thinker built from its config: audio goes through the tower into the decoder, and the feature store's
one-clip-at-a-time prompt is the whole one."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

import numpy as np  # noqa: E402

from yunshu_engine import audio_features, media_probe  # noqa: E402
from yunshu_engine.arch.fish_omni import processor  # noqa: E402
from yunshu_engine.arch.fish_omni.vlm import Model, ModelConfig  # noqa: E402
from yunshu_engine.feature_cache import FeatureStore  # noqa: E402

PAD = 7


def tiny():
    mx.random.seed(0)
    config = ModelConfig.from_dict(
        {
            "model_type": "fish_thinker",
            "audio_token_id": PAD,
            "vocab_size": 64,
            "audio_config": {
                "d_model": 32,
                "encoder_attention_heads": 4,
                "encoder_ffn_dim": 48,
                "encoder_layers": 2,
                "downsample_hidden_size": 4,
                "output_dim": 64,
            },
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "shared_expert_intermediate_size": 32,
                "moe_intermediate_size": 32,
                "rms_norm_eps": 1e-6,
                "vocab_size": 64,
                "max_position_embeddings": 512,
                "rope_parameters": {
                    "rope_type": "default",
                    "mrope_section": [1, 1, 0],
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                },
            },
        }
    )
    model = Model(config)
    mx.eval(model.parameters())
    return model


def prompt(*seconds):
    clips = [
        (0.3 * np.sin(np.arange(int(16000 * s)) * (0.05 + 0.03 * i))).astype(np.float32)
        for i, s in enumerate(seconds)
    ]
    ids = [1]
    for clip in clips:
        ids += [2, *[PAD] * processor.audio_token_count(clip.size), 3]
    features, mask = processor.clip_features(clips)
    data = {
        "input_features": mx.array(features),
        "feature_attention_mask": mx.array(mask),
    }
    return mx.array([ids]), data


def test_audio_reaches_the_decoder_and_clips_encode_the_same_alone():
    model = tiny()
    ids, data = prompt(1.0, 2.5)
    whole = model.get_input_embeddings(ids, **data)
    silent = model.get_input_embeddings(ids)
    slots = np.array(ids[0]) == PAD
    a, b = np.array(whole.inputs_embeds)[0], np.array(silent.inputs_embeds)[0]
    assert not np.allclose(a[slots], b[slots]) and np.allclose(a[~slots], b[~slots])
    logits = model(ids, **data)
    assert getattr(logits, "logits", logits).shape == (1, ids.shape[1], 64)
    parts = audio_features.embed(
        model, ids, None, data, {PAD}, FeatureStore(1 << 24), [("a",), ("b",)]
    )
    found = media_probe.compare_head(
        {k: v for k, v in whole.to_dict().items() if v is not None},
        {k: v for k, v in parts.to_dict().items() if v is not None},
        ids.shape[1],
        ids.shape[1],
    )
    assert found == media_probe.passed
