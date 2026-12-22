"""Converted Fish Thinker against a reference built straight from the source safetensors (gpuq).

Audio tower: Fish's own Apache-2.0 torch encoder (shipped with the ATD checkpoint, the same encoder family) on
CPU with the Thinker's source weights, against ``AudioEncoder`` with the converted weights. Text tower: mlx-vlm's
Qwen3.5-MoE layers, one at a time, loaded from the bf16 source (zero-centred norms shifted and experts split
here, not by the converter), against the same layer loaded from the converted files, both fed the reference
hidden state; the converted layers are also chained to compare the final logits.
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ZERO_CENTRED = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    "language_model.norm.weight",
)


def relative_error(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-12))


class Source:
    def __init__(self, path: Path):
        import mlx.core as mx

        self.mx, self.path = mx, path
        index = path / "model.safetensors.index.json"
        self.map = json.loads(index.read_text())["weight_map"]
        self._open: tuple[str, dict] = ("", {})

    def get(self, key: str):
        shard = self.map[key]
        if shard != self._open[0]:
            self._open = (shard, self.mx.load(str(self.path / shard)))
        return self._open[1][key]

    def under(self, prefix: str) -> dict:
        return {k[len(prefix) :]: self.get(k) for k in self.map if k.startswith(prefix)}


def reference_layer_weights(mx, source: Source, layer: int) -> list:
    out = []
    prefix = f"model.language_model.layers.{layer}."
    for name, value in source.under(prefix).items():
        if (prefix + name).endswith(ZERO_CENTRED):
            value = value.astype(mx.float32) + 1.0
        if name.endswith("conv1d.weight"):
            value = value.transpose(0, 2, 1)
        if name == "mlp.experts.gate_up_proj":
            gate, up = mx.split(value, 2, axis=1)
            out += [
                ("mlp.switch_mlp.gate_proj.weight", gate),
                ("mlp.switch_mlp.up_proj.weight", up),
            ]
        elif name == "mlp.experts.down_proj":
            out.append(("mlp.switch_mlp.down_proj.weight", value))
        else:
            out.append((name, value))
    return out


def judge_audio(ours32: float, ours16: float, torch16: float) -> str:
    """ "" when the tower is right: in float32 it is Fish's own, and in bfloat16 it is no further from the float32
    reference than Fish's own bfloat16 run is."""
    if ours32 > 0.005:
        return f"float32 differs by {ours32:.5f}: a wrong weight or operation"
    if ours16 > 1.5 * torch16 + 0.005:
        return f"bfloat16 {ours16:.5f} against Fish's own bfloat16 {torch16:.5f}"
    return ""


def disagreements(want: np.ndarray, got: np.ndarray, slots: set[int]) -> dict:
    """Where the converted model's greedy token is not the reference's, over ``[positions, vocab]`` logits: text
    positions only (the token after an audio slot is not one the model is asked for), and how close each miss
    was: the reference's lead of its token over the converted model's choice, in logits."""
    out = {"positions": 0, "misses": []}
    for i in range(len(want)):
        if i in slots:
            continue
        out["positions"] += 1
        a, b = int(want[i].argmax()), int(got[i].argmax())
        if a != b:
            top = np.sort(want[i])[-2:]
            out["misses"].append(
                {
                    "position": i,
                    "reference_margin": round(float(want[i, a] - want[i, b]), 3),
                    "reference_top2_gap": round(float(top[1] - top[0]), 3),
                }
            )
    return out


def judge_layer(converted: float, stock: float, between: float) -> str:
    """ "" when a 4-bit layer is what stock quantisation of the source gives: the same error, the same output."""
    if between > 0.005:
        return f"differs from stock quantisation of the source by {between:.5f}"
    if converted > 1.2 * stock + 0.001:
        return f"error {converted:.5f} against stock {stock:.5f}"
    return ""


def fish_encoder(args):
    """Fish's torch encoder on CPU in float32 with the source weights."""

    sys.path.insert(0, str(args.atd_code))
    spec = importlib.util.spec_from_file_location(
        "configuration_fish_atd", args.atd_code / "configuration_fish_atd.py"
    )
    config_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = config_module
    spec.loader.exec_module(config_module)
    from audio_encoder_fish_atd import FishAtdAudioEncoder
    from safetensors import safe_open

    config = json.loads((args.source / "config.json").read_text())
    fields = dict(config["audio_encoder_config"])
    fields.pop("model_type", None)
    fields.pop("dtype", None)
    model = FishAtdAudioEncoder(config_module.FishAtdAudioEncoderConfig(**fields))
    index = json.loads((args.source / "model.safetensors.index.json").read_text())
    state = {}
    for key, shard in index["weight_map"].items():
        if key.startswith("audio_encoder."):
            with safe_open(args.source / shard, framework="pt") as f:
                state[key.removeprefix("audio_encoder.")] = f.get_tensor(key).float()
    model.float().load_state_dict(state, strict=True)
    model.eval()
    return model


def audio_reference(args, mel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``fish_encoder``'s output in float32 and in bfloat16."""
    import torch

    model = fish_encoder(args)
    outs = []
    for dtype in (torch.float32, torch.bfloat16):
        model.to(dtype)
        with torch.no_grad():
            out = model(torch.from_numpy(mel), torch.tensor([mel.shape[1]]))
        outs.append(out.hidden_states.float().numpy())
    return outs[0], outs[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the bf16 checkpoint")
    parser.add_argument("converted", type=Path)
    parser.add_argument("--atd-code", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--min-top1", type=float, default=0.85)
    args = parser.parse_args()
    sys.path.insert(0, str(REPO / "python"))  # this tree, not the installed one
    # exact float32 matmul for this process only, before mlx is loaded: with the M5's TF32 (MLX's default, and
    # what the server runs) the tower is 1.9 % off Fish's float32 on this clip; check_fish_audio_tower.py --both
    os.environ["MLX_ENABLE_TF32"] = "0"

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.cache import KVCache
    from mlx_vlm.utils import load_audio

    from yunshu_engine.arch import fish_omni

    fish_omni.install()
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeDecoderLayer

    from yunshu_engine.arch.fish_omni.processor import (
        FishThinkerProcessor,
        clip_features,
    )
    from yunshu_engine.arch.fish_omni.vlm import ModelConfig, encode_clips
    from yunshu_engine.turn_detect.audio_encoder import AudioEncoder

    config_dict = json.loads((args.converted / "config.json").read_text())
    config = ModelConfig.from_dict(config_dict)
    text = config.text_config
    source, converted = Source(args.source), Source(args.converted)
    bad = []

    # ── audio tower ──
    pcm = np.asarray(load_audio(str(args.wav), sr=16000), dtype=np.float32)
    features, mask = clip_features([pcm])
    frames = int(mask.sum())
    want, torch16 = audio_reference(args, features[0, :, :frames])
    audio = config.audio_config
    encoder = AudioEncoder(
        width=audio.d_model,
        heads=audio.encoder_attention_heads,
        ffn=audio.encoder_ffn_dim,
        layers=audio.encoder_layers,
        channels=audio.downsample_hidden_size,
        output_dim=audio.output_dim,
    )
    encoder.load_weights(list(converted.under("audio_encoder.").items()), strict=True)
    encoder.compute = mx.bfloat16  # the tower as stored, beside Fish's own bfloat16
    got_mx = encode_clips(encoder, mx.array(features), mx.array(mask))
    got = np.array(got_mx.astype(mx.float32))
    if got.shape != want.shape:
        raise SystemExit(f"audio tower: {got.shape} tokens against {want.shape}")
    encoder.compute = mx.float32  # as served
    ours32 = encode_clips(encoder, mx.array(features), mx.array(mask))
    errors = (
        relative_error(np.array(ours32.astype(mx.float32)), want),
        relative_error(got, want),
        relative_error(torch16, want),
    )
    print(
        f"audio tower (MLX_ENABLE_TF32=0): {want.shape[0]} tokens, relative error against Fish float32: ours float32 "
        f"{errors[0]:.5f}, ours bf16 {errors[1]:.5f}, Fish bf16 {errors[2]:.5f}",
        flush=True,
    )
    if why := judge_audio(*errors):
        bad.append(f"audio tower: {why}")

    # ── text tower ──
    processor = FishThinkerProcessor.from_pretrained(str(args.converted))
    question = [
        {"type": "audio"},
        {"type": "text", "text": "What did the speaker say?"},
    ]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = processor(text=prompt, audio=[pcm])["input_ids"]
    length = ids.shape[1]
    slots = np.flatnonzero(np.array(ids[0]) == config.audio_token_id)

    def splice(embeds):
        flat = embeds[0].astype(mx.float32)
        flat[mx.array(slots.astype(np.uint32))] = mx.array(want)
        return flat[None].astype(mx.bfloat16)

    table = source.get("model.language_model.embed_tokens.weight")
    reference = splice(table[ids])
    served_table = nn.QuantizedEmbedding(text.vocab_size, text.hidden_size, 64, 4)
    served_table.load_weights(
        list(converted.under("language_model.model.embed_tokens.").items())
    )
    embeds = served_table(ids).astype(mx.float32)
    embeds[0, mx.array(slots.astype(np.uint32))] = got_mx.astype(mx.float32)
    chained = embeds.astype(mx.bfloat16)
    print(
        f"prompt: {length} tokens ({len(slots)} audio); embedding error "
        f"{relative_error(*(np.array(a.astype(mx.float32)) for a in (chained, reference))):.5f}",
        flush=True,
    )
    del table
    causal = nn.MultiHeadAttention.create_additive_causal_mask(length).astype(
        mx.bfloat16
    )
    quantization = config_dict["quantization"]
    worst = 0.0
    for i in range(text.num_hidden_layers):
        ref_layer = Qwen3_5MoeDecoderLayer(text, i)
        ref_layer.load_weights(reference_layer_weights(mx, source, i), strict=True)
        layer = Qwen3_5MoeDecoderLayer(text, i)
        weights = converted.under(f"language_model.model.layers.{i}.")

        def spec(path, module, i=i, weights=weights):
            if f"{path}.scales" not in weights:
                return False
            return quantization.get(
                f"language_model.model.layers.{i}.{path}",
                {"group_size": 64, "bits": quantization["bits"]},
            )

        nn.quantize(layer, class_predicate=spec)
        layer.load_weights(list(weights.items()), strict=True)
        # the source weights quantised by stock mx.quantize: what 4-bit costs on this layer
        stock = Qwen3_5MoeDecoderLayer(text, i)
        stock.load_weights(reference_layer_weights(mx, source, i), strict=True)
        nn.quantize(stock, class_predicate=spec)

        def run(module, hidden):
            if module.is_linear:
                return module(hidden)
            return module(hidden, mask=causal, cache=KVCache())

        out = run(ref_layer, reference)
        alone = run(layer, reference)
        quantised = run(stock, reference)
        chained = run(layer, chained)
        mx.eval(out, alone, quantised, chained)
        out_np, alone_np, stock_np = (
            np.array(x.astype(mx.float32)) for x in (out, alone, quantised)
        )
        error = relative_error(alone_np, out_np)
        baseline = relative_error(stock_np, out_np)
        between = relative_error(alone_np, stock_np)
        worst = max(worst, error)
        kind = "gdn" if layer.is_linear else "attention"
        print(
            f"layer {i} ({kind}): converted {error:.5f}, stock 4-bit {baseline:.5f}, "
            f"between them {between:.6f}",
            flush=True,
        )
        if why := judge_layer(error, baseline, between):
            bad.append(f"layer {i}: {why}")
        reference = out
        del ref_layer, layer, stock, weights
        mx.clear_cache()

    def head(hidden, norm_weight, lm_head):
        norm = nn.RMSNorm(text.hidden_size, eps=text.rms_norm_eps)
        norm.weight = norm_weight
        return lm_head(norm(hidden)).astype(mx.float32)

    ref_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
    ref_head.weight = source.get("lm_head.weight")
    want_logits = head(
        reference,
        source.get("model.language_model.norm.weight").astype(mx.float32) + 1.0,
        ref_head,
    )
    served_head = nn.QuantizedLinear(
        text.hidden_size, text.vocab_size, False, 64, quantization["bits"]
    )
    served_head.load_weights(list(converted.under("language_model.lm_head.").items()))
    got_logits = head(
        chained, converted.get("language_model.model.norm.weight"), served_head
    )
    p = mx.softmax(want_logits[0], axis=-1, precise=True)
    logq = got_logits[0] - mx.logsumexp(got_logits[0], axis=-1, keepdims=True)
    logp = want_logits[0] - mx.logsumexp(want_logits[0], axis=-1, keepdims=True)
    kl = mx.sum(p * (logp - logq), axis=-1)
    top1 = mx.mean(mx.argmax(want_logits[0], -1) == mx.argmax(got_logits[0], -1))
    print(
        f"end to end: top-1 agreement {top1.item():.4f}, KL mean {kl.mean().item():.4f} "
        f"max {kl.max().item():.4f}; worst layer {worst:.5f}"
    )
    found = disagreements(
        np.array(want_logits[0].astype(mx.float32)),
        np.array(got_logits[0].astype(mx.float32)),
        set(slots.tolist()),
    )
    margins = [m["reference_margin"] for m in found["misses"]]
    print(
        f"text positions: {found['positions'] - len(margins)}/{found['positions']} agree; misses' reference "
        f"margin in logits median {np.median(margins) if margins else 0:.3f}, max {max(margins, default=0):.3f}; "
        f"last position {'agrees' if length - 1 not in {m['position'] for m in found['misses']} else 'differs'}"
    )
    for miss in found["misses"]:
        print("  miss", miss)
    print(
        "reference next token:",
        repr(processor.decode([int(mx.argmax(want_logits[0, -1]).item())])),
        "converted:",
        repr(processor.decode([int(mx.argmax(got_logits[0, -1]).item())])),
    )
    if top1.item() < args.min_top1:
        bad.append("top-1 agreement")
    if bad:
        raise SystemExit(f"outside tolerance: {bad}")
    print("complete")


if __name__ == "__main__":
    main()
