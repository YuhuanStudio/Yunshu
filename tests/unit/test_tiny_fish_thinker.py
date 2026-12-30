"""A tiny fish_thinker built from its config: audio goes through the tower into the decoder, and the feature store's
one-clip-at-a-time prompt is the whole one."""

from __future__ import annotations

import logging

import pytest

from tests.support.fixed_host import fixed_host

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

from yunshu_engine import audio_features, media_probe  # noqa: E402
from yunshu_engine.arch.fish_omni import processor  # noqa: E402
from yunshu_engine.arch.fish_omni.vlm import Model, ModelConfig  # noqa: E402
from yunshu_engine.feature_cache import FeatureStore  # noqa: E402

PAD = 7


CONFIG = {
    "model_type": "fish_thinker",
    "audio_token_id": PAD,
    "vocab_size": 64,
    "audio_config": {
        "d_model": 32,
        "encoder_attention_heads": 4,
        "encoder_ffn_dim": 48,
        "encoder_layers": 2,
        "downsample_hidden_size": 4,
        "output_dim": 128,
    },
    "text_config": {
        "model_type": "qwen3_5_moe_text",
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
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
            "mrope_section": [3, 3, 2],
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    },
}


def tiny():
    mx.random.seed(0)
    config = ModelConfig.from_dict(CONFIG)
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


def save_checkpoint(path):
    """``tiny()`` as a converted checkpoint: config, weights and a word tokenizer with the audio template."""
    import json

    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    special = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<|audio_start|>",
        "<|audio_end|>",
    ]
    special += ["<|endoftext|>", "<|pad|>", "<|audio_pad|>"]
    assert special.index("<|audio_pad|>") == PAD
    words = special + ["user", "assistant", "hi", "what", "is", "said", "?"]
    words += [f"w{i}" for i in range(64 - len(words))]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, "<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|im_end|>",
        pad_token="<|pad|>",
        unk_token="<unk>",
        additional_special_tokens=special[1:],
    )
    tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m.role }} "
        "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}"
        "{% if p.type == 'text' %} {{ p.text }} "
        "{% else %} <|audio_start|> <|audio_pad|> <|audio_end|> {% endif %}"
        "{% endfor %}{% endif %} <|im_end|> {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
    )
    tokenizer.save_pretrained(path)
    # as a converted checkpoint is: bf16 (the packed layer's dtype) with a quantized text model
    model = tiny()
    model.set_dtype(mx.bfloat16)
    nn.quantize(model.language_model, group_size=32, bits=4)
    mx.eval(model.parameters())
    mx.save_safetensors(
        str(path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    config = dict(CONFIG, eos_token_id=2, pad_token_id=6)
    config["architectures"] = ["FishThinkerModel"]
    config["quantization"] = {"group_size": 32, "bits": 4}
    (path / "config.json").write_text(json.dumps(config))


def test_a_spoken_question_is_answered_through_the_engine(
    tmp_path, monkeypatch, caplog
):
    """The whole served path, which a forward of the model alone does not reach (the driver's media request)."""
    import asyncio
    import base64
    import io
    import wave

    monkeypatch.setenv("YUNSHU_APC_DISK", "0")
    caplog.set_level(logging.INFO)
    save_checkpoint(tmp_path)
    from yunshu_engine.engine import Engine
    from yunshu_engine.utils.hardware import is_paravirtual_metal

    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x10\x00" * 24000)
    audio = {"data": base64.b64encode(out.getvalue()).decode(), "format": "wav"}
    turn = {
        "role": "user",
        "content": [
            {"type": "input_audio", "input_audio": audio},
            {"type": "text", "text": "what is said ?"},
        ],
    }

    async def run():
        engine = Engine(str(tmp_path))
        await engine.start()
        try:
            first = await engine.generate(messages=[turn], max_tokens=4)
            # The next conversation turn also works on the VM's generic driver.
            again = [turn, {"role": "assistant", "content": "hi"}, turn]
            second = await engine.generate(messages=again, max_tokens=4)
            return engine._has_audio, engine._processor, first, second
        finally:
            await engine.stop()

    with fixed_host(monkeypatch):
        has_audio, loaded, first, second = asyncio.run(run())
    assert has_audio and loaded is not None
    expected = (
        "Apple Paravirtual Metal: generic-layer round driver without APC or speculation"
        if is_paravirtual_metal()
        else "Round driver layer: packed"
    )
    assert expected in caplog.text
    assert first["completion_tokens"] and second["completion_tokens"]
