"""Community MLX builds of Inkling-2-Mini (oQ4e, mlx-community style) loaded through the stock mlx-vlm model class.

The official checkpoint names its tensors ``model.llm.layers.N.attn.wq_du`` ...; the community builds use the model-native names
(``model.layers.N.attn.in_proj`` ...), quantize the dense attention to 8-bit affine, keep the NVFP4 experts of layers 0-19 bit for bit and
requantize layers 20-23 to 4-bit affine. ``mlx_vlm.models.inkling2.Model.sanitize`` only reads the official names, so such a build loaded with
every attention and controller tensor dropped as "unexpected" (or not at all). ``remap`` rewrites a community weight dict to the names of the
model's own modules and ``quantization_table`` the per-module quantization of its config, so the standard loader quantizes exactly the modules the
file stored quantized.

Every row below was read off the data (``scripts/research/inkling2_community_probe.py``: correlation 1.0000 of the dequantized community rows
against the official bf16 projections; NVFP4 weight and scale bytes identical; ``global_scale`` is the official ``amax``, i.e. 2688 x the official
``weight_scale_2``):

    in_proj    [8600]  rows  q 0:3072 | k 3072:4096 | v 4096:5120 | r 5120:5504 | gate 5504:8576 | sink 8576:8600   (sliding layers outside the loop core)
    q_proj     [6552]  rows  q 0:3072 | r 3072:3456 | gate 3456:6528 | sink 6528:6552          k_proj / v_proj [1056]: k (v) 0:1024 | weight_proj 1024:1056
    loop_down  [4, 2, W, R] -> controllers c: down_weight [R, 2W] = loop_down[c].transpose(2, 0, 1).reshape(R, 2W), c = attn, k, v, mlp
    loop_gain_forget [4, R, 2W] -> gain_weight = [:, :W].T, forget_weight = [:, W:].T
    loop_message.query [4, W] = message_queries[layer - core_start]; *_conv [C, 4] = the official [C, 1, 4]; k_static / v_static = static_w
"""

from __future__ import annotations

import logging
import re
from typing import Any

import mlx.core as mx

logger = logging.getLogger(__name__)

_PREFIX = "language_model.model.layers."
_IN_PROJ = (
    ("q_proj", 3072),
    ("k_proj", 1024),
    ("v_proj", 1024),
    ("r_proj", 384),
    ("gate_proj", 3072),
    ("sink_proj", 24),
)
_Q_PROJ = (("q_proj", 3072), ("r_proj", 384), ("gate_proj", 3072), ("sink_proj", 24))
_NORMS = {
    "attn_norm": "input_layernorm",
    "mlp_norm": "post_attention_layernorm",
    "q_input_norm": "q_input_layernorm",
    "k_input_norm": "k_input_layernorm",
    "v_input_norm": "v_input_layernorm",
}
_LEAVES = ("weight", "scales", "biases")
_NVFP4 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
_OUTER = 2688.0  # the official `outer_scale_denominator` of every NVFP4 tensor


def is_community(weights: dict) -> bool:
    """The weights use the model-native names (``model.layers.N...``) instead of the official ``model.llm.layers.N...``."""
    return "model.embed.weight" in weights or any(
        k.startswith("model.layers.0.attn.") for k in weights
    )


def _rows(weights: dict, out: dict, src: str, dst: str, spans) -> None:
    """Split the quantized (or dense) matrix ``src`` row-wise into the named projections under ``dst``."""
    at = 0
    for name, n in spans:
        for leaf in _LEAVES:
            tensor = weights.get(f"{src}.{leaf}")
            if tensor is not None:
                out[f"{dst}.{name}.{leaf}"] = tensor[at : at + n]
        at += n


def _query(value: mx.array) -> mx.array:
    """The community build stores a single attention-residual query as [1, W]; the model holds it as [W] (several queries stay [n, W])."""
    return value.reshape(-1) if value.ndim == 2 and value.shape[0] == 1 else value


def _controller_dtype(value: mx.array) -> mx.array:
    """The official controller weights are bf16; the community build stores them fp32 holding exactly-bf16 values (checked)."""
    low = value.astype(mx.bfloat16)
    if bool(mx.array_equal(low.astype(mx.float32), value.astype(mx.float32))):
        return low
    return value


def remap(weights: dict, config: dict) -> dict:
    """Community weight dict -> the names ``mlx_vlm.models.inkling2.Model`` loads (its ``sanitize`` passes these through)."""
    text = config.get("text_config", config)
    width = int(text["hidden_size"])
    loop = text.get("loop_config") or {}
    core = range(int(loop.get("core_start", 0)), int(loop.get("core_end", 0)))
    out: dict = {}
    messages: dict[int, Any] = {}
    layer_re = re.compile(r"^model\.layers\.(\d+)\.(.*)$")
    for key, value in weights.items():
        if key.startswith("vision_tower."):
            out["model.visual." + key[len("vision_tower.") :]] = value
            continue
        if key.startswith(("mtp.", "mask_embed")):
            continue
        if key.startswith("lm_head."):
            out["language_model." + key] = value
            continue
        if key.startswith("model.embed."):
            out["language_model.model.embed_tokens." + key[len("model.embed.") :]] = (
                value
            )
            continue
        m = layer_re.match(key)
        if m is None:
            if key.startswith("model."):
                out["language_model." + key] = (
                    _query(value) if key.endswith(".query") else value
                )
            else:
                out[key] = value
            continue
        layer, sub = int(m.group(1)), m.group(2)
        base = f"{_PREFIX}{layer}."
        name, _, rest = sub.partition(".")
        if name in _NORMS:
            out[base + _NORMS[name] + "." + rest] = value
        elif name == "attn_input" or name == "mlp_input":
            out[
                base
                + ("attention_input" if name == "attn_input" else "mlp_input")
                + "."
                + rest
            ] = _query(value)
        elif name in ("attn_conv", "mlp_conv"):
            out[base + name.replace("_conv", "_sconv") + ".conv.weight"] = (
                value.reshape(*value.shape, 1)
            )
        elif name == "loop_message":
            messages[layer] = value
        elif name == "loop_down":
            for c, ctl in enumerate(("attn", "k", "v", "mlp")):
                out[base + f"controllers.{ctl}.down_weight"] = _controller_dtype(
                    value[c].transpose(2, 0, 1).reshape(value.shape[-1], -1)
                )
        elif name == "loop_gain_forget":
            for c, ctl in enumerate(("attn", "k", "v", "mlp")):
                out[base + f"controllers.{ctl}.gain_weight"] = _controller_dtype(
                    value[c][:, :width].T
                )
                out[base + f"controllers.{ctl}.forget_weight"] = _controller_dtype(
                    value[c][:, width:].T
                )
        elif name == "attn":
            _attention(layer, rest, value, out, base)
        elif name == "mlp":
            _mlp(rest, value, out, base)
        else:
            out[base + sub] = value
    if messages:
        out["language_model.model.message_queries"] = mx.stack(
            [messages[layer] for layer in sorted(messages)]
        )
        if sorted(messages) != list(core):
            raise ValueError(
                f"loop_message queries of layers {sorted(messages)} do not cover the loop core {list(core)}"
            )
    # the fused attention matrices carry three leaves each (weight / scales / biases): split every leaf by rows
    for key in list(weights):
        m = re.match(
            r"^model\.layers\.(\d+)\.attn\.(in_proj|q_proj|k_proj|v_proj)\.weight$", key
        )
        if m is None:
            continue
        layer, which = int(m.group(1)), m.group(2)
        src = f"model.layers.{layer}.attn.{which}"
        dst = f"{_PREFIX}{layer}.self_attn"
        if which == "in_proj":
            _rows(weights, out, src, dst, _IN_PROJ)
        elif which == "q_proj":
            _rows(weights, out, src, dst, _Q_PROJ)
        else:
            # k_proj / v_proj: the key (value) rows, then the 32 rows of the dynamic convolution's weight projection
            conv = which[0] + "_sconv.weight_proj"
            for leaf in _LEAVES:
                tensor = weights.get(f"{src}.{leaf}")
                if tensor is not None:
                    out[f"{dst}.{which}.{leaf}"] = tensor[:1024]
                    out[f"{dst}.{conv}.{leaf}"] = tensor[1024:]
    return out


def _attention(layer: int, rest: str, value: mx.array, out: dict, base: str) -> None:
    name, _, leaf = rest.partition(".")
    if name in ("in_proj", "q_proj", "k_proj", "v_proj"):
        return  # split by the caller (it needs all three leaves)
    target = {
        "o_proj": "o_proj",
        "q_scale": "q_scale",
        "r_scale": "rel_scale",
        "rel_proj": "rel_proj",
    }.get(name)
    if target is not None:
        out[base + "self_attn." + target + ("." + leaf if leaf else "")] = value
    elif name in ("k_conv", "v_conv"):
        out[base + f"self_attn.{name[0]}_sconv.conv.weight"] = value.reshape(
            *value.shape, 1
        )
    elif name in ("k_static", "v_static"):
        out[base + f"self_attn.{name[0]}_sconv.static_weight"] = value
    else:
        out[base + "self_attn." + rest] = value


def _mlp(rest: str, value: mx.array, out: dict, base: str) -> None:
    from mlx_vlm.models.inkling.inkling import _split_gate_up

    name, _, leaf = rest.partition(".")
    if name == "router_weight":
        out[base + "mlp.gate_weight"] = value
    elif name == "router_bias":
        out[base + "mlp.e_score_correction_bias"] = value
    elif name == "experts":
        which, _, kind = leaf.partition(".")
        projections = ("gate_proj", "up_proj") if which == "w13" else ("down_proj",)
        if kind == "global_scale":
            for projection in projections:
                out[base + f"mlp.switch_mlp.{projection}.weight_scale_2"] = (
                    value / _OUTER
                )
            return
        parts = _split_gate_up(value) if which == "w13" else (value,)
        for projection, part in zip(projections, parts, strict=True):
            out[base + f"mlp.switch_mlp.{projection}.{kind}"] = part
    else:
        out[base + "mlp." + rest] = value


def quantization_table(quantization: dict) -> dict:
    """The community config's per-module quantization (model-native paths) as the model class's module paths."""
    table = {
        k: v for k, v in quantization.items() if k in ("group_size", "bits", "mode")
    }
    for path, setting in quantization.items():
        if not isinstance(setting, dict):
            continue
        if path == "model.embed":
            table["language_model.model.embed_tokens"] = setting
        elif path == "lm_head":
            table["language_model.lm_head"] = setting
        elif m := re.match(r"^model\.layers\.(\d+)\.attn\.(\w+)$", path):
            base = f"{_PREFIX}{m.group(1)}.self_attn."
            which = m.group(2)
            names = {
                "in_proj": [n for n, _ in _IN_PROJ],
                "q_proj": [n for n, _ in _Q_PROJ],
                "k_proj": ["k_proj", "k_sconv.weight_proj"],
                "v_proj": ["v_proj", "v_sconv.weight_proj"],
                "o_proj": ["o_proj"],
            }.get(which, [])
            for n in names:
                table[base + n] = setting
        elif m := re.match(r"^model\.layers\.(\d+)\.mlp\.experts\.(w13|w2)$", path):
            projections = (
                ("gate_proj", "up_proj") if m.group(2) == "w13" else ("down_proj",)
            )
            for projection in projections:
                table[f"{_PREFIX}{m.group(1)}.mlp.switch_mlp.{projection}"] = setting
        else:
            table[path] = setting
    return table
