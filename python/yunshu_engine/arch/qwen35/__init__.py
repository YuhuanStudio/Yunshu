"""Packed Qwen3.5 family (dense and MoE): ``forward.py`` packed rows, slot-buffer decode, MTP / DFlash."""

from ..manifest import ApcCapacity, Family, Support, no, yes
from ..manifest import Feature as F
from .hooks import Qwen35Hooks as LOAD_HOOKS  # noqa: F401  (the engine's install hook, see arch/manifest.py)

MANIFEST: dict[F, Support] = {
    F.SPEC_MTP: yes("checkpoint MTP head"),
    F.SPEC_DFLASH: yes("external DFlash drafter, tree verify"),
    F.SPEC_NGRAM: no("spec runs through the head / DFlash batch, not row drafters"),
    F.COPY_DRAFT: yes(
        "MTP head rows (window at most MAX_WINDOW - 1) and DFlash rows (sampled / guided rows too)"
    ),
    F.KV_INT8: yes("slot buffers bf16 or int8"),
    F.SPLIT_INVARIANT_PREFILL: yes("64-aligned APC checkpoints, atoms merge"),
    F.CUTS_CHANGE_NO_BIT: yes(
        "with the split plan installed: the projections run the row-invariant lane matmul"
    ),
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

# The console's family name; the dense 27B (64 layers, width 5120) is the first-tier checkpoint of the family (tuned and measured)
FAMILY = Family(
    name="Qwen3.5",
    first_tier=(
        (
            ("num_hidden_layers", 64),
            ("full_attention_interval", 4),
            ("hidden_size", 5120),
        ),
    ),
)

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
        # the 20% margin covers short history growth and the chunk overhead of a nominal fit
        margin=1.2,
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
    "minicpmo5_5": (
        "none",
        "o55 speed2 / speed3 2026-12-30 (M5 Max, one request, 256 tokens; the community DFlash drafter against none): code 242.9 vs 156.2 tok/s, prose 129.2 vs 156.3, zh 84.9 vs 158.3; 8 requests 163 vs 369",
    ),
}

# model_type -> {(num_hidden_layers, hidden_size): the same-commit run where the checkpoint MTP head decoded slower than no drafting};
# read by spec_select: such a checkpoint takes plain decode by default (YUNSHU_DRAFT=mtp still forces the head). Delete the entry when
# the head's round beats the plain step (docs/research/perf/INVCOST_1130.md: head rounds are not pipelined, ~16 ms host graph build).
MEASURED_MTP_LOSS: dict[str, dict[tuple[int, int], str]] = {
    "qwen3_5": {
        (
            32,
            4096,
        ): "invcost-svs3-9b-main / -mine (Qwen3.5-9B-MLX-4bit, same session): free-row decode MTP 62.4 / 60.4 tok/s vs no drafting 72.5 (main) / 80.7 (shared decode step)",
        (
            24,
            1024,
        ): "invcost-svs4-0.8B (Qwen3.5-0.8B-MLX-bf16): free-row decode MTP 81.9 vs no drafting 243.5 tok/s; without the fp32 copy of the vocabulary head (889688c03, M3 Max, 256 tokens) 2.77 vs 1.74 s, four rows 6.35 vs 3.46 s",
        (
            24,
            2048,
        ): "invcost-svs4-2B (Qwen3.5-2B-MLX-bf16): free-row decode MTP 30.6 vs no drafting 107.2 tok/s; without the fp32 copy of the vocabulary head (889688c03, M3 Max, 256 tokens) 4.78 vs 4.01 s, four rows 12.0 vs 7.09 s",
    },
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


def install_mlx_vlm_model() -> None:
    """The model_types of this family that mlx-vlm does not ship (``fish_thinker``, ``minicpmo5_5``)."""
    from .. import fish_omni, minicpm_o

    fish_omni.install()
    minicpm_o.install()


def tokenizer_fence_classes() -> tuple[type, ...]:
    from transformers.models.qwen3_5.tokenization_qwen3_5 import Qwen3_5Tokenizer

    return (Qwen3_5Tokenizer,)
