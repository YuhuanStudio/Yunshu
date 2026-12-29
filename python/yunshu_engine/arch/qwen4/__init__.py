"""Flash-Next (Qwen4): HC / QSA / GDN / MoE forward, row caches, HyperState head, FlashNextDFlash."""

import dataclasses

from ..manifest import ApcCapacity, Family, Support, Traits, no, yes
from ..manifest import Feature as F
from . import ple_prepare as PREPARE  # noqa: F401, N812  (registry.prepare_module reads it)
from .family import PREVIEW_MODEL_TYPE, QWEN4_MODEL_TYPES
from .hooks import Qwen4Hooks as LOAD_HOOKS  # noqa: F401  (the engine's install hook, see arch/manifest.py)
from .ple_residency import ple_lookup_stats as RESIDENCY_STATS  # noqa: F401, N812  (weight_residency.ple_lookup_stats reads it)

# Flash-Next prefill is not split-invariant: its spans are the grid the APC checkpoints sit on; drafts block - 1 per round.
# A Qwen4 checkpoint loads mlx-vlm's Qwen3-VL processor, so a frame's time is said the way that processor says it.
TRAITS: dict[str, Traits] = {
    t: Traits(
        prefill_step=2048,
        draft_block_offset=1,
        frame_time_pattern="<{seconds:.1f} seconds>",
    )
    for t in QWEN4_MODEL_TYPES
}
# every Qwen4 checkpoint (the preview and the official release) is first tier: the Flash-Next layer, kernels and drafters are tuned for the architecture
FAMILY = Family(name="Qwen4", first_tier=((),))

# the official release renders its chat protocol in Python (qwen4_chat); the preview checkpoints ship a Jinja template
TRAITS["qwen4_moe"] = dataclasses.replace(
    TRAITS["qwen4_moe"], chat_encoder="qwen4_chat"
)

MANIFEST: dict[F, Support] = {
    F.SPEC_MTP: yes("hyper-state head"),
    F.SPEC_DFLASH: yes("FlashNextDFlash"),
    F.SPEC_NGRAM: no("spec runs through the head / DFlash batch, not row drafters"),
    F.COPY_DRAFT: yes(
        "MTP head rows and DFlash rows, chains of at most COPY_DEPTH (the width the chain verify is certified for)"
    ),
    F.KV_INT8: no(
        "Flash-Next serves bf16 KV only (FlashNextBatch rejects other formats)"
    ),
    F.SPLIT_INVARIANT_PREFILL: yes(
        "install_split_prefill: stock quantized matmul with the step GDN kernel, 64-aligned checkpoints, the last "
        "checkpoint captured inside the final span (NAX devices; without NAX the spans keep the stock prefill)"
    ),
    F.CUTS_CHANGE_NO_BIT: no(
        "its split prefill runs MLX's stock quantized matmul, which picks a kernel by the row count"
    ),
    F.REPLAY_SLOTS: no(
        "its prefill is not split-invariant: a stored tail holds the numbers of the path that came first (cold or restored), and a "
        "repeat of a prompt is rare (about 1 % of real prompts over 1K tokens) and saves about 55 ms"
    ),
    F.SLOT_DECODE: no("rows keep their own caches"),
    F.LAZY_HEAD: yes(),
    F.IDENTITY_LOGITS: no("the layer returns hidden rows; HC mix + head make logits"),
    F.PER_TOKEN_ROWS: yes(),
    F.ROW_ADAPTERS: no(
        "Flash-Next rows share one forward; LoRA is rejected for this layer"
    ),
    F.FN_TRACE: yes("fn_span log lines"),
    F.UPSTREAM_ROWS: no("the Flash-Next chain forward, not the model's upstream one"),
}

from ..manifest import Block as B

# model_type -> (automatic speculative choice, the same-commit A/B run that measured it); read by spec_select. Only the
# preview checkpoint is measured; the official release takes the head through spec_select's unmeasured rule until its own run.
MEASURED_DRAFT: dict[str, tuple[str, str]] = dict.fromkeys(
    (PREVIEW_MODEL_TYPE,),
    (
        "mtp",
        "triage-fn-mtp-vs-dflash3-258c14457298: Flash-Next decode prose 58.1 (DFlash2) vs 76.6 (MTP) tok/s, code 65.1 vs 82.75, zh 55.9 vs 76.55; an engine workaround, not a model fact: the drafter card (SGLang) has DFlash2 above MTP (1.63-1.82x vs 1.35-1.59x over AR), our per-row verify cost (~4.8 ms/row) inverts it, so re-measure this entry once PERF lands the multi-row verify fix",
    ),
)

BLOCKS: dict[B, Support] = {
    B.LANE_MATMUL: no(
        "measured exclusion: lane projections for the dense mixers lost the paired run slicek-fn-lane-decode3 (2026-11-19, "
        "DFlash-drafted: decode prose -8.2 %, zh -11.8 %, ttft_warm@70 +34.8 %); the lane matmul is not faster than the "
        "singleton qmv at the Flash-Next dense shapes. Re-measure against the MTP default only with a new kernel"
    ),
    B.FUSED_SWIGLU_XSUM: no(
        "structural exclusion (not a paired measurement): SiLU * up is fused inside expert_gateup for the routed and the shared "
        "expert, and the xsum variant only feeds the Qwen3.5 verify_qmm lane, which no Flash-Next layer calls"
    ),
    B.ATTN_PREP: no(
        "structural exclusion (not a paired measurement): QSA attention prepares its q / k / v, indexer keys and block "
        "summaries inside its own chain kernels; the packed Qwen3.5 prep kernel has no QSA layout"
    ),
    B.INT8_KV: no("Flash-Next serves bf16 KV only"),
    B.SLOT_KV: no("rows keep their own caches"),
    B.FUSED_HEADS: yes(),
    B.ROUTED_MOE: yes("fused router + experts"),
    B.GDN_ROWS: no("own chunked GDN (kernels/qwen4_gdn.py)"),
}

# Empirical resident size of a stored checkpoint, from the checkpoints the running engine had written:
# 61.5 MiB fixed (the 30 GDN recurrent states at fp32 plus their conv states) and 26092 B per token.
# The per-token part is the attention geometry (20480) plus what the geometry cannot see: the QSA indexer keys,
# positions and block summaries (3564) and the MTP layer's own K/V (2048), at 1.27x the geometry rate. The derived
# fallback in engine._derived_apc_capacity reads the admission probe, which measures the geometry alone, so it is
# that much low; a shape this table does not measure keeps falling through to it.
APC_CAPACITY: tuple[ApcCapacity, ...] = (
    ApcCapacity(
        match=(
            ("num_hidden_layers", 40),
            ("full_attention_interval", 4),
            ("num_key_value_heads", 2),
            ("head_dim", 256),
            ("linear_num_value_heads", 32),
            ("linear_key_head_dim", 128),
            ("linear_value_head_dim", 128),
        ),
        fixed_bytes=64536592,
        per_token_bytes=26092,
        # the family tables' margin: short history growth and the chunk overhead of a nominal fit
        margin=1.2,
        calibrated_from=(
            "102 chunked APC checkpoints of Qwen4-35B-A3B-oQ4e-mtp at 8960..87936 tokens, every array of each "
            "checkpoint's own chunk manifest accounted for; the fixed part is identical in all of them"
        ),
    ),
)


def defer_cache_types() -> tuple[type, ...]:
    """Cache classes whose APC checkpoints are captured lazily: every Qwen4-family language module's
    ``QSAKVCache`` (K/V plus the QSA indexer keys, positions and block summaries)."""
    from yunshu_engine.arch.qwen4.family import qwen4_model_modules

    return tuple(
        m.QSAKVCache
        for m in qwen4_model_modules("language")
        if hasattr(m, "QSAKVCache")
    )


def defer_alias_seg_min() -> tuple[int, ...]:
    """The QSA two-segment threshold for the APC deferred-checkpoint alias decision (``apc_manager``): at or above
    this offset a decode append goes into the separate ``seg_tail`` buffer, so the prefix K/V buffer a lazy capture
    view pins is never written in place and aliasing the deferred copy is safe. A ``collect`` hook: one value."""
    from yunshu_engine.arch.qwen4.kernels import qsa_index_capacity

    return (int(qsa_index_capacity.seg_min),)


def tokenizer_fence_classes() -> tuple[type, ...]:
    """The stock fast tokenizer ``tokenizer_compat`` builds from ``tiktoken.model`` (byte-level BPE, no normalizer, the control
    tokens non-normalized added tokens): encoding the text after a ``<|im_end|>`` separately is exact (the library splits at
    added tokens before it pre-tokenizes), so an agent turn tokenizes only what follows the previous turn's last fence."""
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    return (TokenizersBackend,)
