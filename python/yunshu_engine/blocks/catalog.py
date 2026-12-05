"""Catalog of block kinds: structure test, invariance default, requirements, validation, how each kind runs.

Data only (stdlib). A plan kind must be a key here. What a kind RUNS as is not a hand-kept status: ``execution`` derives it
from code truth. ``bound`` (a registered executable block that an adapter lists in its ``binds``), ``executable`` (registered,
no adapter binds it: dense decode or an install consumes it, or it waits for its wiring row), ``declared`` (no block class: the
row's ``served_by`` says what runs it) or ``none`` (nothing runs it; the row's ``reason`` says why the plan keeps the
generic layer). Family names appear only in ``validated_on``.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass


@dataclass(frozen=True)
class BlockSpec:
    block: str
    kind: str
    structure: str
    split_invariant: bool
    needs: tuple[str, ...]
    validated_on: tuple[str, ...]
    # a kind with no registered block: what runs it ("" for a registered block)
    served_by: str
    reason: str  # a limit or a gap of the kind ("" when none)


def _row(
    block: str,
    kind: str,
    structure: str,
    *,
    validated_on: tuple[str, ...] = (),
    needs: tuple[str, ...] = (),
    served_by: str = "",
    reason: str = "",
) -> BlockSpec:
    return BlockSpec(
        block, kind, structure, False, needs, validated_on, served_by, reason
    )


_ROWS: tuple[BlockSpec, ...] = (
    _row(
        "attention",
        "plain_gqa",
        "q_proj,k_proj,v_proj,o_proj,rope and none of q_norm,k_norm,sinks,window_size",
    ),
    _row(
        "attention", "qk_norm_gqa", "q_proj,k_proj,v_proj,o_proj,rope and q_norm,k_norm"
    ),
    _row(
        "attention",
        "staged_gqa",
        "q_proj,k_proj,v_proj,o_proj with an output gate (gate_proj / g_proj), norms after rope (query_layernorm / key_layernorm), "
        "attn_sub_norm, or no rope; nothing else beyond q_norm,k_norm",
        reason="bound for the per-row ``native`` call only; the slot-KV ``__call__`` raises NotImplementedError and the dense "
        "layer lists the kind as unproven",
    ),
    _row(
        "attention",
        "gated_qk_norm_gqa",
        "qk_norm_gqa structure and q_proj rows == 2 * heads * head_dim (output gate)",
        validated_on=("qwen35", "qwen4"),
        served_by="the model's own gated attention class: the blocks.kv attention patcher registry, the attn_chain prologue / "
        "epilogue kernels, and (split-invariant prefill) the owned body of arch/qwen35/attn_split; no registered block class by "
        "decision (it would repeat that arithmetic)",
    ),
    _row(
        "attention",
        "gated_delta",
        "layer has linear_attn or conv1d + A_log (GDN recurrence); cfg layer_types[i] == linear_attention",
        validated_on=("qwen35", "qwen4"),
        reason="the GDN kernel installs (GDNWindowRecurrence.install); no adapter binds the block per layer",
    ),
    _row(
        "attention",
        "sliding_window_attention",
        "cfg layer_types[i] == sliding_attention, or sliding_window > 0 with no layer_types, or attn has window_size",
        validated_on=("gemma4", "dsv4"),
        needs=("fused_sdpa",),
        reason="served through ``native_rows`` in the stacked generic layer (every windowed family on that layer); the slot-KV batched ``__call__`` "
        "(a decode set with rotating-window slot KV) is on line-fix-modm2-1128 and raises NotImplementedError for int8 slot KV",
    ),
    _row(
        "attention",
        "mla_attention",
        "cfg kv_lora_rank > 0 and q_lora_rank present",
        validated_on=("glm5", "dsv4"),
        needs=("row_count_invariant_embed_q", "row_count_invariant_unembed_out"),
        reason="registered and unit tested, not bound: MLA models decode per row on the generic layer (post-release row 2)",
    ),
    _row(
        "attention",
        "kv_shared_attention",
        "q_proj and o_proj with no k_proj / v_proj in a config with shared-KV layers",
        validated_on=("gemma4",),
        reason="bound for the per-row ``native`` call only (the keys and values come in as ``shared_kv``); the slot-KV ``__call__`` raises "
        "NotImplementedError and the dense layer lists the kind as unproven",
    ),
    _row(
        "attention",
        "other",
        "else: the reason names the missing or extra attribute",
        reason="no structural block",
    ),
    _row("mlp", "swiglu_dense", "gate_proj,up_proj,down_proj"),
    _row(
        "mlp",
        "geglu_dense",
        "gate_proj,up_proj,down_proj with a gate activation other than SiLU (cfg hidden_activation / hidden_act); the block "
        "runs the module's own GeGLU (SwiGLU arithmetic would change its output)",
        validated_on=("gemma4",),
    ),
    _row(
        "mlp",
        "plain_mlp",
        "an (up, down) projection pair (up_proj / down_proj, c_fc / c_proj, fc1 / fc2, dense_h_to_4h / dense_4h_to_h, fc_in / fc_out) and no gate; "
        "the activation is the module's own child or the candidate (gelu, gelu_approx, gelu_fast_approx, relu2, relu, silu) the bind probe finds bit-equal",
        reason="bound for the per-row ``native`` call only; the dense layer lists the kind as unproven",
    ),
    _row(
        "mlp",
        "gated_mlp",
        "two input projections and an output projection under other names (c_fc_0 / c_fc_1 / c_proj, w1 / w3 / w2, w1 / w2 / c_proj); the gate order "
        "and activation (swiglu, geglu_approx, geglu) are the ones the bind probe finds bit-equal",
        reason="bound for the per-row ``native`` call only; the dense layer lists the kind as unproven",
    ),
    _row(
        "mlp",
        "swiglu_fused_dense",
        "gate_up_proj (gate and up in one projection) and down_proj",
        validated_on=("glm5",),
        served_by="the model's own MLP forward (the dense decode layer has no block for it and keeps it off)",
    ),
    _row(
        "mlp",
        "routed_moe",
        "cfg n_routed_experts or num_experts > 0 for layers not dense-replaced; mlp has router gate",
        validated_on=("glm5", "dsv4", "qwen3-moe"),
        reason="registered; the packed hybrid layers run it, no generic adapter binds it (module router + experts "
        "are the arithmetic)",
    ),
    _row(
        "mlp",
        "other",
        "else: the reason names the missing or extra attribute",
        reason="no structural block",
    ),
    _row(
        "kv",
        "slot_ragged",
        "plain or qk-norm attention",
        served_by="the round driver's slot buffers (round_driver/batch.py) read through blocks.kv.slot_attention",
    ),
    _row(
        "kv",
        "rotating_window",
        "sliding-window attention",
        served_by="blocks/attn_window attends the last window keys of the ordinary slot buffer: there is no ring cache",
        reason="no rotating ring cache",
    ),
    _row(
        "kv",
        "mla_latent",
        "MLA attention, one latent entry per token",
        reason="latent slots exist in blocks/attn_mla but no decode set carries them (post-release row 2)",
    ),
    _row(
        "kv",
        "mla_latent_indexed",
        "MLA attention with a sparse indexer",
        needs=("per_row_topk",),
        reason="registered and unit tested, not bound (post-release row 2)",
    ),
    _row(
        "kv",
        "compressed",
        "cfg compress_ratios[i] > 0",
        validated_on=("dsv4",),
        needs=("group_aligned_pooling",),
        reason="registered, not bound; the compressor is not span invariant (P-2.1-dsv4-compress)",
    ),
    _row(
        "kv",
        "kv_shared",
        "attention reads an earlier layer's KV: the layer holds no cache of its own",
        validated_on=("gemma4",),
        served_by="the model's own forward",
    ),
    _row(
        "kv",
        "recurrent_state",
        "gated_delta layer: GDN conv + state",
        validated_on=("qwen35", "qwen4"),
        served_by="the recurrent caches / slot state the GDN kernels read",
    ),
)

CATALOG: dict[tuple[str, str], BlockSpec] = {
    (spec.block, spec.kind): spec for spec in _ROWS
}


def execution(
    block: str,
    kind: str,
    *,
    registered: Collection[tuple[str, str]],
    bound: Collection[tuple[str, str]],
) -> str:
    """What runs ``block:kind``, from code truth: ``registered`` (``blocks.registry.MODULES`` keys), ``bound`` (the union of
    the adapters' ``binds``). ``bound`` / ``executable`` / ``declared`` / ``none``."""
    spec = CATALOG[(block, kind)]
    key = (block, kind)
    if key in registered:
        return "bound" if key in bound else "executable"
    return "declared" if spec.served_by else "none"


def unsupported_reason(
    block: str,
    kind: str,
    *,
    registered: Collection[tuple[str, str]],
    bound: Collection[tuple[str, str]],
) -> str:
    """ "" when something runs the kind (``execution`` is not ``none``), else the row's reason; unknown pairs get an error text."""
    if (block, kind) not in CATALOG:
        return f"unknown block {block}:{kind}"
    if execution(block, kind, registered=registered, bound=bound) != "none":
        return ""
    return CATALOG[(block, kind)].reason
