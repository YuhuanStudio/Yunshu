"""MiniCPM-o 5.5: a tiny release goes through the converter, loads, sees and hears; its encoder is the reference's."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from yunshu_engine.arch.minicpm_o import audio_layout  # noqa: E402
from yunshu_engine.arch.minicpm_o.processor import (  # noqa: E402
    MiniCPMO55Processor,
    expand_audio,
)
from yunshu_engine.arch.minicpm_o.vlm import Model, ModelConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SPECIAL = [
    "<unk>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<image>",
    "</image>",
    "<slice>",
    "</slice>",
    "<image_id>",
    "</image_id>",
    "\n",
    "<|tts_eos|>",
]
VOCAB = 128
SOURCE = {
    "version": "5.5",
    "architectures": ["MiniCPMO"],
    "model_type": "minicpmo",
    "text_model_type": "qwen3_5_moe_text",
    "mrope_mode": "canvas",
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "hidden_size": 128,
    "intermediate_size": 32,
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
    "shared_expert_intermediate_size": 64,
    "moe_intermediate_size": 64,
    "rms_norm_eps": 1e-6,
    "vocab_size": VOCAB,
    "max_position_embeddings": 4096,
    "eos_token_id": 2,
    "tie_word_embeddings": False,
    "downsample_mode": "16x",
    "insert_layer_id": 0,
    "rope_parameters": {
        "rope_type": "default",
        "mrope_section": [3, 3, 2],
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
    },
    "vision_config": {
        "model_type": "minicpmv4_7_vision",
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "image_size": 980,
        "patch_size": 14,
        "window_kernel_size": [2, 2],
    },
    "audio_config": {
        "model_type": "whisper",
        "d_model": 32,
        "encoder_layers": 2,
        "encoder_attention_heads": 4,
        "encoder_ffn_dim": 128,
        "num_mel_bins": 80,
        "max_source_positions": 1500,
    },
}


def tokenizer(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = SPECIAL + [f"w{i}" for i in range(VOCAB - len(SPECIAL))]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, "<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
        additional_special_tokens=SPECIAL[1:],
    )
    tok.save_pretrained(path)
    return tok


def release_names(model: Model) -> dict:
    """The model's weights under the names, shapes and norm convention of the release."""
    from mlx.utils import tree_flatten

    flat, out = dict(tree_flatten(model.parameters())), {}
    for key, v in flat.items():
        if key.endswith("switch_mlp.up_proj.weight"):
            continue
        if key.endswith("switch_mlp.gate_proj.weight"):
            v = mx.concatenate([v, flat[key.replace("gate_proj", "up_proj")]], axis=1)
            key = key.replace("switch_mlp.gate_proj.weight", "experts.gate_up_proj")
        key = key.replace("switch_mlp.down_proj.weight", "experts.down_proj")
        if key.endswith("conv1d.weight") or key.startswith("audio_tower.conv"):
            v = v.transpose(0, 2, 1) if key.endswith("weight") else v
        if key.endswith("patch_embedding.weight"):
            v = v.transpose(0, 3, 1, 2)
        for a, b in (
            ("language_model.model.", "llm.model."),
            ("language_model.lm_head.", "llm.lm_head."),
            ("vit_merger.", "vpm.vit_merger."),
            ("vision_tower.", "vpm."),
            ("merger.", "resampler."),
            ("audio_tower.", "apm."),
        ):
            if key.startswith(a):
                key = b + key[len(a) :]
                break
        if key.startswith("llm.") and key.endswith(
            (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "q_norm.weight",
                "k_norm.weight",
                "model.norm.weight",
            )
        ):
            v = v - 1.0
        out[key] = mx.contiguous(v)
    out["tts.emb_text.weight"] = mx.zeros((2, 2))
    return out


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    source, out = (tmp_path_factory.mktemp(n) for n in ("release", "converted"))
    tok = tokenizer(source)
    (source / "config.json").write_text(json.dumps(SOURCE))
    sys.path.insert(0, str(ROOT / "scripts"))
    import convert_minicpm_o as script

    ids = {t: tok.convert_tokens_to_ids(t) for t in SPECIAL}
    config = script.build_config(SOURCE, ids.__getitem__)
    mx.random.seed(3)
    model = Model(ModelConfig.from_dict(json.loads(json.dumps(config))))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    weights = sorted(release_names(model).items())
    half, names = len(weights) // 2, {}
    for n, part in enumerate((weights[:half], weights[half:]), 1):
        name = f"model-{n:05d}-of-00002.safetensors"
        mx.save_safetensors(str(source / name), dict(part))
        names |= {k: name for k, _ in part}
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": names})
    )
    argv, sys.argv = sys.argv, ["convert", str(source), str(out)]
    try:
        # "\n" is whitespace to this word tokenizer
        script.TOKENS, kept = dict(script.TOKENS), script.build_config
        script.build_config = lambda cfg, _: kept(cfg, ids.__getitem__)
        (source / "generation_config.json").write_text('{"eos_token_id": [2, 3]}')
        script.main()
    finally:
        script.build_config, sys.argv = kept, argv
    return model, source, out


def test_the_converter_gives_the_model_its_own_weights_back(converted):
    from mlx.utils import tree_flatten

    model, _, out = converted
    config = json.loads((out / "config.json").read_text())
    assert config["model_type"] == "minicpmo5_5"
    ends = json.loads((out / "generation_config.json").read_text())["eos_token_id"]
    assert ends == [2, 3, SPECIAL.index("<|tts_eos|>")]
    held = {}
    for path in out.glob("*.safetensors"):
        held |= mx.load(str(path))
    held = Model.sanitize(None, held)
    want = dict(tree_flatten(model.parameters()))
    quantized = {
        k.removesuffix(".scales") + ".weight" for k in held if k.endswith(".scales")
    }
    assert want.keys() == {k for k in held if not k.endswith((".scales", ".biases"))}
    assert "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight" in quantized
    assert not any(k.startswith(("vision", "audio", "merger")) for k in quantized)
    for key, value in want.items():
        if key in quantized:
            q = config["quantization"].get(
                key.removesuffix(".weight"), config["quantization"]
            )
            p = key.removesuffix(".weight")
            got = mx.dequantize(
                held[key], held[p + ".scales"], held[p + ".biases"], q["group_size"], q["bits"]
            )  # fmt: skip
            assert mx.abs(got - value).max().item() < 0.05, key
        else:
            # a bf16 norm goes down by one and up again: within one step of the format
            assert mx.allclose(held[key], value, atol=1 / 128).item(), key


def test_a_shard_that_is_missing_stops_before_the_config(converted, tmp_path):
    _, source, _ = converted
    for path in source.iterdir():
        if not path.name.startswith("model-00002"):
            (tmp_path / path.name).write_bytes(path.read_bytes())
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/convert_minicpm_o.py"),
            str(tmp_path),
            str(tmp_path / "o"),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode and not (tmp_path / "o/config.json").exists()


def test_the_encoder_is_whispers_with_a_mask_of_whole_seconds():
    torch = pytest.importorskip("torch")
    from transformers import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    from yunshu_engine.arch.minicpm_o.vlm import AudioConfig, ChunkedAudioModel

    torch.manual_seed(0)
    audio = dict(SOURCE["audio_config"])
    ref = WhisperEncoder(
        WhisperConfig(**audio, attn_implementation="eager", decoder_layers=1)
    ).eval()
    ours = ChunkedAudioModel(AudioConfig.from_dict(audio))
    weights = {k: mx.array(v.detach().numpy()) for k, v in ref.state_dict().items()}
    ours.load_weights(list(ours.sanitize(weights).items()))
    mel = np.random.default_rng(0).normal(size=(80, 330)).astype(np.float32)
    with torch.no_grad():
        x = torch.from_numpy(mel)[None]
        x = torch.nn.functional.gelu(ref.conv1(x))
        x = torch.nn.functional.gelu(ref.conv2(x)).permute(0, 2, 1)
        steps = x.shape[1]
        assert steps == audio_layout.encoder_steps(330)
        x = x + ref.embed_positions.weight[:steps]
        mask = torch.full((steps, steps), float("-inf"))
        for i in range(steps):
            mask[i, : (i // 50 + 1) * 50] = 0
        for layer in ref.layers:
            got = layer(x, mask[None, None])
            x = got[0] if isinstance(got, tuple) else got
        want = ref.layer_norm(x)[0].numpy()
    got = np.array(ours(mx.array(mel)))
    assert np.abs(got - want).max() < 1e-4
    # and the mask matters: the first second does not hear the third
    mel[:, 250:] = 0
    assert np.abs(np.array(ours(mx.array(mel)))[:50] - got[:50]).max() < 1e-5


@pytest.mark.parametrize("seconds", [0.02, 0.3, 1.0, 2.37, 30.0, 30.05, 61.3])
def test_a_clip_has_as_many_slots_as_features(converted, seconds):
    model, source, _ = converted
    proc = MiniCPMO55Processor(tokenizer=tokenizer(source))
    clip = np.sin(np.arange(int(16000 * seconds)) * 0.05).astype(np.float32)
    features, mask = proc.clip_features([clip])
    frames = int(mask[0].sum())
    tokens = model.encode_clip(mx.array(features[0, :, :frames])).shape[0]
    assert tokens == audio_layout.audio_token_count(clip.size) >= 1


def test_marks_and_clips_must_match():
    assert expand_audio("a<audio>./</audio>b", [2]) == (
        "a<|audio_start|><|audio_pad|><|audio_pad|><|audio_end|>b"
    )
    with pytest.raises(ValueError, match="1 audio placeholders for 2"):
        expand_audio("a<audio>./</audio>b", [2, 3])


def test_a_prompt_with_two_pictures_and_two_sounds(converted):
    model, source, _ = converted
    proc = MiniCPMO55Processor(tokenizer=tokenizer(source))
    rng = np.random.default_rng(1)
    pictures = [
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
        for h, w in ((300, 420), (900, 700))
    ]
    clips = [np.sin(np.arange(n) * 0.03).astype(np.float32) for n in (16000, 40000)]
    text = (
        " w1 (<image>./</image>) w2 <audio>./</audio> w3 (<image>./</image>) "
        "<audio>./</audio> w4 "
    )
    data = proc(text=text, images=pictures, audio=clips)
    ids = mx.array(data["input_ids"])
    flat = np.array(ids[0])
    assert (flat == SPECIAL.index("<|audio_pad|>")).sum() == sum(
        audio_layout.audio_token_count(c.size) for c in clips
    )
    extra = {
        k: v
        for k, v in data.items()
        if k not in ("input_ids", "pixel_values", "attention_mask")
    }
    found = model.get_input_embeddings(ids, data["pixel_values"], **extra)
    n = ids.shape[1]
    assert found.position_ids.shape == (3, 1, n)
    # sounds count on like text; a picture is a canvas, so the whole is shorter than its tokens
    pos = np.array(found.position_ids[:, 0])
    sound = np.flatnonzero(flat == SPECIAL.index("<|audio_pad|>"))[:5]
    assert (np.diff(pos[:, sound]) == 1).all() and (pos[0, sound] == pos[2, sound]).all()  # fmt: skip
    assert int(found.rope_deltas.reshape(-1)[0].item()) < 0
    changed = model.get_input_embeddings(
        ids, data["pixel_values"], **{**extra, "input_features": extra["input_features"] * 0.5}
    )  # fmt: skip
    moved = (
        np.abs(
            np.array((changed.inputs_embeds - found.inputs_embeds).astype(mx.float32))[
                0
            ]
        ).max(-1)
        > 0
    )
    assert set(np.flatnonzero(moved)) <= set(np.flatnonzero(flat == SPECIAL.index("<|audio_pad|>")))  # fmt: skip
    assert moved.any()


def test_a_decode_step_hands_the_hidden_dtype_on(converted):
    """The router's fp32 values must not turn every later layer into fp32 (12-30: 33 instead of 70 tok/s on the real model)."""
    from yunshu_engine.blocks.mlp import RoutedMoE

    model, _, _ = converted
    mlp = model.language_model.model.layers[0].mlp

    class Verifier:
        def _feed_forward(self, block, x):
            return block(x).astype(mx.float32)

    x = mx.ones((1, 3, 128), dtype=mx.bfloat16)
    assert RoutedMoE(mlp).verified(Verifier(), x).dtype == mx.bfloat16


def test_an_unquantized_block_keeps_its_lanes(converted):
    from yunshu_engine.arch.qwen35 import routed_rows

    lm = converted[0].language_model
    assert routed_rows.plan_of(lm.model.layers[0].mlp) is None
    assert routed_rows.stock_layout_paths(lm) == ()
    assert routed_rows.step(lm.model.layers[0].mlp, mx.ones((2, 128))) is None
