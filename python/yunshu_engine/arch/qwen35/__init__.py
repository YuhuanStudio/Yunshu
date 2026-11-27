"""Packed Qwen3.5 family (dense and MoE): ``forward.py`` packed rows, slot-buffer decode, MTP / DFlash."""

from ..manifest import ApcCapacity, Support, no, yes
from ..manifest import Feature as F
from .hooks import Qwen35Hooks as LOAD_HOOKS  # noqa: F401  (the engine's install hook, see arch/manifest.py)

MANIFEST: dict[F, Support] = {
    F.SPEC_MTP: yes("checkpoint MTP head"),
    F.SPEC_DFLASH: yes("external DFlash drafter, tree verify"),
    F.SPEC_NGRAM: no("spec runs through the head / DFlash batch, not row drafters"),
    F.COPY_DRAFT: yes("MTP head rows (window at most MAX_WINDOW - 1) and DFlash rows (sampled / guided rows too)"),
    F.KV_INT8: yes("slot buffers bf16 or int8"),
    F.SPLIT_INVARIANT_PREFILL: yes("64-aligned APC checkpoints, atoms merge"),
    F.REPLAY_SLOTS: yes(),
    F.SLOT_DECODE: yes(),
    F.LAZY_HEAD: yes(),
    F.IDENTITY_LOGITS: no("the layer returns hidden rows; the lane head makes logits"),
    F.PER_TOKEN_ROWS: yes(),
    F.FN_TRACE: no("Flash-Next telemetry only"),
    F.ROW_ADAPTERS: no(
        "packed rows share one forward; LoRA is rejected for the packed layer"
    ),
    F.UPSTREAM_ROWS: no("the packed forward, not the model's upstream one"),
}

# Empirical resident size: ~160 MiB + 130 KiB per token (within 0.6% of three measured points).
APC_CAPACITY: tuple[ApcCapacity, ...] = (
    ApcCapacity(
        match=(
            ("num_hidden_layers", 64),
            ("full_attention_interval", 4),
            ("num_key_value_heads", 4),
            ("head_dim", 256),
            ("hidden_size", 5120),
        ),
        fixed_bytes=160 << 20,
        per_token_bytes=130 << 10,
        margin=1.2,  # the 20% margin covers short history growth and the chunk overhead of a nominal fit
        calibrated_from="8K/32K/64K checkpoint resident-byte probes, Qwen3.8-27B",
    ),
)

from ..manifest import Block as B

# model_type -> (automatic speculative choice, the same-commit A/B run that measured it); read by spec_select.
MEASURED_DRAFT: dict[str, tuple[str, str]] = {
    "qwen3_5": (
        "dflash",
        "triage-27b-dflash-explicit-vs-mtp-050b46e62df9 (qwen3.8-27b-oq4e-mtp, 32 pairs each): decode prose 78.1 (DFlash2) vs 55.25 (MTP) tok/s, code 96.0 vs 63.15, zh 52.65 vs 48.9; cold TTFT 1K 984.6 vs 974.9 ms, 8K 7666.8 vs 7592.95 ms (-1%, same)",
    ),
}

BLOCKS: dict[B, Support] = {
    B.LANE_MATMUL: yes("blocks/linear.py LaneLinear, tensorfold lane_qmm"),
    B.FUSED_SWIGLU_XSUM: yes("omlx verify kernels"),
    B.ATTN_PREP: yes("packed attention prep"),
    B.INT8_KV: yes(),
    B.SLOT_KV: yes(),
    B.FUSED_HEADS: yes(),
    B.ROUTED_MOE: yes("Qwen3.5-MoE layers"),
    B.GDN_ROWS: yes(),
}


def tokenizer_fence_classes() -> tuple[type, ...]:
    from transformers.models.qwen3_5.tokenization_qwen3_5 import Qwen3_5Tokenizer

    return (Qwen3_5Tokenizer,)
