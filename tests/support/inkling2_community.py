"""A tiny community-layout Inkling-2 checkpoint (the oQ4e naming: ``model.layers.N.attn.in_proj`` ...) built from the tiny official one.

The official tiny is loaded by the engine into the model's own modules; its parameters are written back under the community names with the
community quantization (dense attention, embedding and head as 8-bit affine; NVFP4 experts bit for bit; controllers fp32). The inverse of
``yunshu_engine.arch.inkling2.community.remap``, so ``remap(build(x))`` must give back the official load: equal tensors where nothing is
quantized, dequantized-close where the attention is."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

NVFP4 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
AFFINE8 = {"group_size": 64, "bits": 8, "mode": "affine"}


def load_official(path: Path):
    from yunshu_engine.arch import registry
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import scope

    config = json.loads((path / "config.json").read_text())
    eng = Engine(str(path))
    eng._estream_resident = 0.0
    eng._text_only = True
    eng._has_vision = False
    with scope.family_scope(registry.load_hooks(config).family):
        return eng._load_vision_model(path)


def _community_query(q: mx.array) -> mx.array:
    """The community build keeps a single attention-residual query as [1, W]."""
    return q.reshape(1, -1) if q.ndim == 1 else q


def _quantize(out: dict, name: str, weight: mx.array) -> None:
    wq, scales, biases = mx.quantize(weight, group_size=64, bits=8)
    out[f"{name}.weight"], out[f"{name}.scales"], out[f"{name}.biases"] = (
        wq,
        scales,
        biases,
    )


def community_weights(model, official: Path) -> tuple[dict, dict]:
    """(weights in the community names, the community quantization table)."""
    params = dict(tree_flatten(model.parameters()))
    text = model.language_model
    cfg = text.config
    loop = cfg.loop_config
    core = range(loop.core_start, loop.core_end)
    out: dict = {}
    quant: dict = {"group_size": 64, "bits": 4, "mode": "affine"}
    pre = "language_model.model."
    _quantize(out, "model.embed", params[pre + "embed_tokens.weight"])
    quant["model.embed"] = AFFINE8
    _quantize(out, "lm_head", params["language_model.lm_head.weight"])
    quant["lm_head"] = AFFINE8
    out["model.embed_norm.weight"] = params[pre + "embed_norm.weight"]
    out["model.norm.weight"] = params[pre + "norm.weight"]
    out["model.final_input.query"] = _community_query(params[pre + "final_input.query"])
    for layer in range(cfg.num_hidden_layers):
        b = f"{pre}layers.{layer}."
        c = f"model.layers.{layer}."
        sliding = cfg.layer_is_sliding(layer)
        names = (
            ("q", "k", "v", "r", "gate", "sink")
            if sliding
            else ("q", "r", "gate", "sink")
        )
        mats = [params[b + f"self_attn.{n}_proj.weight"] for n in names]
        if sliding:
            _quantize(out, c + "attn.in_proj", mx.concatenate(mats, axis=0))
            quant[c + "attn.in_proj"] = AFFINE8
            out[c + "attn.k_conv"] = params[
                b + "self_attn.k_sconv.conv.weight"
            ].reshape(-1, 4)
            out[c + "attn.v_conv"] = params[
                b + "self_attn.v_sconv.conv.weight"
            ].reshape(-1, 4)
        else:
            _quantize(out, c + "attn.q_proj", mx.concatenate(mats, axis=0))
            for n in ("k", "v"):
                dense = mx.concatenate(
                    [
                        params[b + f"self_attn.{n}_proj.weight"],
                        params[b + f"self_attn.{n}_sconv.weight_proj.weight"],
                    ],
                    axis=0,
                )
                _quantize(out, c + f"attn.{n}_proj", dense)
                quant[c + f"attn.{n}_proj"] = AFFINE8
                out[c + f"attn.{n}_static"] = params[
                    b + f"self_attn.{n}_sconv.static_weight"
                ]
            quant[c + "attn.q_proj"] = AFFINE8
        _quantize(out, c + "attn.o_proj", params[b + "self_attn.o_proj.weight"])
        quant[c + "attn.o_proj"] = AFFINE8
        out[c + "attn.q_scale"] = params[b + "self_attn.q_scale"]
        out[c + "attn.r_scale"] = params[b + "self_attn.rel_scale"]
        out[c + "attn.rel_proj"] = params[b + "self_attn.rel_proj"]
        out[c + "attn_conv"] = params[b + "attn_sconv.conv.weight"].reshape(-1, 4)
        out[c + "mlp_conv"] = params[b + "mlp_sconv.conv.weight"].reshape(-1, 4)
        out[c + "mlp_input.query"] = _community_query(params[b + "mlp_input.query"])
        if layer:
            out[c + "attn_input.query"] = _community_query(
                params[b + "attention_input.query"]
            )
        if sliding:
            out[c + "attn_norm.weight"] = params[b + "input_layernorm.weight"]
        else:
            for n in ("q", "k", "v"):
                out[c + f"{n}_input_norm.weight"] = params[
                    b + f"{n}_input_layernorm.weight"
                ]
        out[c + "mlp_norm.weight"] = params[b + "post_attention_layernorm.weight"]
        out[c + "mlp.router_weight"] = params[b + "mlp.gate_weight"].astype(mx.float32)
        out[c + "mlp.router_bias"] = params[b + "mlp.e_score_correction_bias"]
        sw = b + "mlp.switch_mlp."
        gate, up = params[sw + "gate_proj.weight"], params[sw + "up_proj.weight"]
        gs, us = params[sw + "gate_proj.scales"], params[sw + "up_proj.scales"]
        out[c + "mlp.experts.w13.weight"] = mx.stack([gate, up], axis=-2).reshape(
            gate.shape[0], -1, gate.shape[-1]
        )
        out[c + "mlp.experts.w13.scales"] = mx.stack([gs, us], axis=-2).reshape(
            gs.shape[0], -1, gs.shape[-1]
        )
        out[c + "mlp.experts.w13.global_scale"] = (
            params[sw + "gate_proj.weight_scale_2"] * 2688.0
        )
        out[c + "mlp.experts.w2.weight"] = params[sw + "down_proj.weight"]
        out[c + "mlp.experts.w2.scales"] = params[sw + "down_proj.scales"]
        out[c + "mlp.experts.w2.global_scale"] = (
            params[sw + "down_proj.weight_scale_2"] * 2688.0
        )
        quant[c + "mlp.experts.w13"] = NVFP4
        quant[c + "mlp.experts.w2"] = NVFP4
        if layer in core:
            ctls = ("attn", "k", "v", "mlp")
            down = [params[b + f"controllers.{n}.down_weight"] for n in ctls]
            out[c + "loop_down"] = mx.stack(
                [d.reshape(d.shape[0], 2, -1).transpose(1, 2, 0) for d in down]
            ).astype(mx.float32)
            out[c + "loop_gain_forget"] = mx.stack(
                [
                    mx.concatenate(
                        [
                            params[b + f"controllers.{n}.gain_weight"].T,
                            params[b + f"controllers.{n}.forget_weight"].T,
                        ],
                        axis=1,
                    )
                    for n in ctls
                ]
            ).astype(mx.float32)
            out[c + "loop_message.query"] = params[pre + "message_queries"][
                layer - loop.core_start
            ]
    for key, value in mx.load(str(next(official.glob("*.safetensors")))).items():
        if key.startswith("model.visual."):
            out["vision_tower." + key[len("model.visual.") :]] = value
    return out, quant


def build(official: Path, out_dir: Path) -> dict:
    """Write the community tiny to ``out_dir``; returns its quantization table."""
    model = load_official(official)
    weights, quant = community_weights(model, official)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "model.safetensors"), weights)
    for f in official.iterdir():
        if f.suffix == ".safetensors" or f.name in (
            "hf_quant_config.json",
            "model.safetensors.index.json",
        ):
            continue
        if f.is_file():
            shutil.copy(f, out_dir / f.name)
    config = json.loads((official / "config.json").read_text())
    config.pop("quantization_config", None)
    config["text_config"].pop("quantization_config", None)
    config["quantization"] = quant
    (out_dir / "config.json").write_text(json.dumps(config))
    return quant
