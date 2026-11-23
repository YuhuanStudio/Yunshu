"""Catalog of block kinds: structure test, invariance default, requirements, validation, status and reason.

Data only (stdlib). A plan kind must be a key here; a row that is not ``engaged`` gives ``unsupported_reason``
so the model keeps the generic per-row layer. Family names appear only in ``validated_on``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BlockSpec:
    block: str
    kind: str
    structure: str
    split_invariant: bool
    needs: tuple[str, ...]
    validated_on: tuple[str, ...]
    status: str
    reason: str


_ENGAGED = "engaged"
_PLANNED = "planned"

_ROWS: tuple[BlockSpec, ...] = (
    BlockSpec(
        "attention",
        "plain_gqa",
        "q_proj,k_proj,v_proj,o_proj,rope and none of q_norm,k_norm,sinks,window_size",
        False,
        (),
        (),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "attention",
        "qk_norm_gqa",
        "q_proj,k_proj,v_proj,o_proj,rope and q_norm,k_norm",
        False,
        (),
        (),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "attention",
        "gated_qk_norm_gqa",
        "qk_norm_gqa structure and q_proj rows == 2 * heads * head_dim (output gate); declared as a patcher-served block: "
        "the model's own gated attention class runs through the blocks.kv attention patcher registry and the attn_chain "
        "prologue / epilogue kernels (no separate executable class by decision: it would repeat that arithmetic)",
        False,
        (),
        ("qwen35", "qwen4"),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "attention",
        "gated_delta",
        "layer has linear_attn or conv1d + A_log (GDN recurrence); cfg layer_types[i] == linear_attention",
        False,
        (),
        ("qwen35", "qwen4"),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "attention",
        "sliding_window_attention",
        "cfg layer_types[i] == sliding_attention, or sliding_window > 0 with no layer_types, or attn has window_size",
        False,
        ("fused_sdpa",),
        ("gemma4", "dsv4"),
        _PLANNED,
        "window block not shared yet (M-8)",
    ),
    BlockSpec(
        "attention",
        "mla_attention",
        "cfg kv_lora_rank > 0 and q_lora_rank present",
        False,
        ("row_count_invariant_embed_q", "row_count_invariant_unembed_out"),
        ("glm5", "dsv4"),
        _PLANNED,
        "MLA block not shared yet (M-6)",
    ),
    BlockSpec(
        "attention",
        "kv_shared_attention",
        "q_proj and o_proj with no k_proj / v_proj in a config with shared-KV layers; declared: reads an earlier layer's "
        "keys and values, the model's own forward serves it (no executable block)",
        False,
        (),
        ("gemma4",),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "attention",
        "other",
        "else: the reason names the missing or extra attribute",
        False,
        (),
        (),
        _PLANNED,
        "no structural block",
    ),
    BlockSpec(
        "mlp",
        "swiglu_dense",
        "gate_proj,up_proj,down_proj",
        False,
        (),
        (),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "mlp",
        "geglu_dense",
        "gate_proj,up_proj,down_proj with a gate activation other than SiLU (cfg hidden_activation / hidden_act); declared: "
        "the model's own MLP forward runs it (SwiGLU arithmetic would change its output)",
        False,
        (),
        ("gemma4",),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "mlp",
        "swiglu_fused_dense",
        "gate_up_proj (gate and up in one projection) and down_proj; declared: the model's own MLP forward runs it "
        "(the dense decode layer has no block for it and keeps it off)",
        False,
        (),
        ("glm5",),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "mlp",
        "routed_moe",
        "cfg n_routed_experts or num_experts > 0 for layers not dense-replaced; mlp has router gate",
        False,
        (),
        ("glm5", "dsv4", "qwen3-moe"),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "mlp",
        "other",
        "else: the reason names the missing or extra attribute",
        False,
        (),
        (),
        _PLANNED,
        "no structural block",
    ),
    BlockSpec(
        "kv",
        "slot_ragged",
        "plain or qk-norm attention",
        False,
        (),
        (),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "kv",
        "rotating_window",
        "sliding-window attention",
        False,
        (),
        (),
        _PLANNED,
        "window ring not shared yet (M-8)",
    ),
    BlockSpec(
        "kv",
        "mla_latent",
        "MLA attention, one latent entry per token",
        False,
        (),
        (),
        _PLANNED,
        "MLA latent cache not shared yet (M-6)",
    ),
    BlockSpec(
        "kv",
        "mla_latent_indexed",
        "MLA attention with a sparse indexer",
        False,
        ("per_row_topk",),
        (),
        _PLANNED,
        "sparse indexer not shared yet (M-6)",
    ),
    BlockSpec(
        "kv",
        "compressed",
        "cfg compress_ratios[i] > 0",
        False,
        ("group_aligned_pooling",),
        ("dsv4",),
        _PLANNED,
        "compressor not span invariant (P-2.1-dsv4-compress)",
    ),
    BlockSpec(
        "kv",
        "kv_shared",
        "attention reads an earlier layer's KV: the layer holds no cache of its own",
        False,
        (),
        ("gemma4",),
        _ENGAGED,
        "",
    ),
    BlockSpec(
        "kv",
        "recurrent_state",
        "gated_delta layer: GDN conv + state",
        False,
        (),
        ("qwen35", "qwen4"),
        _ENGAGED,
        "",
    ),
)

CATALOG: dict[tuple[str, str], BlockSpec] = {
    (spec.block, spec.kind): spec for spec in _ROWS
}


def unsupported_reason(block: str, kind: str) -> str:
    """Return "" when the block kind is engaged, else its planned reason; unknown pairs get an error text."""
    spec = CATALOG.get((block, kind))
    if spec is None:
        return f"unknown block {block}:{kind}"
    if spec.status == _ENGAGED:
        return ""
    return spec.reason
