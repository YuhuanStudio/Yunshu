"""Qwen4 MTP head quantization remap (mlx-vlm cc939cce + b7c82763 parity).

The per-layer quantization overrides a checkpoint writes for its native MTP
head may use any head-key prefix — including the Qwen4-MLX-pack
``language_model.model.mtp.*`` form — and may describe the fused expert
tensors whose sanitize() splits them into switch_mlp projections. The remap
resolves both at the drafter-relative module paths the load predicate sees.
Pure dict logic: no MLX, no checkpoint.

Merge semantics mirror upstream exactly (``{**quantization, **remapped}``):
a prefixed source entry wins over a RELATIVE target entry (the remapped dict
overrides), while a prefixed TARGET entry wins over the prefixed source
(setdefault keeps it). For a consistent checkpoint the predicate's tensor-
geometry inference masks an override miss, so these are the observable
contracts of the remap; the detection/sanitize half of the prefix fix is
tested in test_qwen4_mtp.py.
"""

from yunshu_engine.arch.qwen4.mtp import (
    MTP_EXPERT_PROJECTIONS,
    _remap_mtp_quantization,
)

WIDE = {"group_size": 128, "bits": 8, "mode": "affine"}
FOUR_BIT = {"group_size": 64, "bits": 4, "mode": "affine"}


def test_prefixed_entries_become_relative_keys():
    quant = _remap_mtp_quantization(
        {
            "group_size": 64,
            "bits": 4,
            "model.mtp.fc_embedding": FOUR_BIT,
            "language_model.mtp.layers.0.self_attn.q_proj": WIDE,
            "language_model.model.mtp.layers.0.mlp.gate": False,
        }
    )
    assert quant["fc_embedding"] == FOUR_BIT
    assert quant["layers.0.self_attn.q_proj"] == WIDE
    assert quant["layers.0.mlp.gate"] is False
    # the originals stay visible (upstream merges {**quantization, **remapped})
    assert quant["model.mtp.fc_embedding"] == FOUR_BIT


def test_fused_expert_override_is_inherited_by_the_split_targets():
    source = "layers.0.mlp.experts.gate_up_proj"
    quant = _remap_mtp_quantization({"mtp." + source: WIDE})
    gate_proj, up_proj = MTP_EXPERT_PROJECTIONS[source]
    assert quant[gate_proj] == WIDE
    assert quant[up_proj] == WIDE
    down = MTP_EXPERT_PROJECTIONS["layers.0.mlp.experts.down_proj"][0]
    assert down not in quant


def test_prefixed_source_beats_a_relative_target_entry():
    # {**quantization, **remapped}: the source-derived (remapped) entry wins
    # over a relative one
    source = "layers.0.mlp.experts.down_proj"
    target = MTP_EXPERT_PROJECTIONS[source][0]
    quant = _remap_mtp_quantization({"mtp." + source: WIDE, target: FOUR_BIT})
    assert quant[target] == WIDE


def test_prefixed_target_entry_wins_over_the_prefixed_source():
    source = "layers.0.mlp.experts.down_proj"
    target = MTP_EXPERT_PROJECTIONS[source][0]
    quant = _remap_mtp_quantization({"mtp." + source: WIDE, "mtp." + target: FOUR_BIT})
    # both strip to the same relative key; setdefault then keeps the target's
    assert quant[target] == FOUR_BIT


def test_unprefixed_top_level_config_passes_through():
    quant = _remap_mtp_quantization({"group_size": 64, "bits": 4, "mode": "affine"})
    assert quant == {"group_size": 64, "bits": 4, "mode": "affine"}
