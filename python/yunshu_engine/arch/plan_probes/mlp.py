"""MLP probe table (MODM DESIGN section 2, M-5/M-6).

Classifies one layer's MLP block from config keys and module attributes only: no model_type and no class-name
dispatch. Stdlib only; no mlx import.
"""

from __future__ import annotations

from typing import Any

from yunshu_engine.arch.plan import BlockChoice


def _moe_config(cfg: dict) -> bool:
    return int(cfg.get("n_routed_experts") or cfg.get("num_experts") or 0) > 0


def _routed_layer(cfg: dict, index: int) -> bool:
    step = int(cfg.get("decoder_sparse_step") or 1)
    return (
        index >= int(cfg.get("first_k_dense_replace") or 0)
        and index not in (cfg.get("mlp_only_layers") or ())
        and (index + 1) % max(step, 1) == 0
    )


_SILU = ("silu", "swish")
_GATED_ALIASES = ((("c_fc_0", "c_fc_1"), "c_proj"), (("w1", "w3"), "w2"), (("w1", "w2"), "c_proj"))  # = blocks.mlp.GATED_ALIASES
_PLAIN_PAIRS = (("up_proj", "down_proj"), ("c_fc", "c_proj"), ("fc1", "fc2"), ("dense_h_to_4h", "dense_4h_to_h"), ("fc_in", "fc_out"))  # = blocks.mlp.PLAIN_MLP_PAIRS


def _gate_activation(cfg: dict) -> str | None:
    """The gated MLP's activation as the config names it (``hidden_activation`` or ``hidden_act``); None when it names none:
    never a default (an mlx-lm args class that lacks the key says nothing about what its MLP computes)."""
    named = cfg.get("hidden_activation") or cfg.get("hidden_act")
    return str(named).lower() if named else None


def mlp_kind(module: Any, cfg: dict, index: int) -> BlockChoice:
    """The MLP block of layer ``index``: routed_moe, swiglu_dense, geglu_dense (a non-SiLU gate activation), swiglu_fused_dense (one gate_up_proj), or other with the reason it is unsupported."""
    if module is None:
        return BlockChoice("other", unsupported="no MLP module")
    if _moe_config(cfg) and _routed_layer(cfg, index):
        if hasattr(module, "switch_mlp"):
            return BlockChoice("routed_moe")
        return BlockChoice("other", unsupported="routed experts without switch_mlp")
    if all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")):
        activation = _gate_activation(cfg)
        if activation is None:  # fail closed: the module's own forward runs
            return BlockChoice(
                "other",
                unsupported="gate activation unknown (the config names no hidden_act / hidden_activation)",
            )
        if activation not in _SILU:  # GeGLU etc.: SwiGLU arithmetic would change the output
            return BlockChoice("geglu_dense")
        return BlockChoice("swiglu_dense")
    if all(hasattr(module, name) for name in ("gate_up_proj", "down_proj")):
        return BlockChoice("swiglu_fused_dense")
    if any(all(hasattr(module, name) for name in (*pair, down)) for pair, down in _GATED_ALIASES):
        return BlockChoice("gated_mlp")  # gate / up / down under other names; the bind probe picks the gate order and activation
    if any(all(hasattr(module, name) for name in pair) for pair in _PLAIN_PAIRS):
        return BlockChoice("plain_mlp")  # no gate: down(act(up(x))); the activation is the module's own or the bind probe's pick
    return BlockChoice("other", unsupported="MLP is not gate / up / down SwiGLU")
