"""Every other mlx-vlm family: the model's own upstream forward per row, no drafter (``generic.py``)."""

from ..manifest import CheckpointAliases, MtpHead, PrefillOnlyCaches, Support, no, yes
from ..manifest import Feature as F
from .hooks import GenericHooks as LOAD_HOOKS  # noqa: F401  (the engine's install hook, see arch/manifest.py)

MANIFEST: dict[F, Support] = {
    F.SPEC_MTP: no("the generic layer takes no drafter"),
    F.SPEC_DFLASH: no("the generic layer takes no drafter"),
    F.SPEC_NGRAM: yes(
        "n-gram, draft LM, Gemma-4 assistant, checkpoint head (DSpark, MTP) row drafters"
    ),
    F.COPY_DRAFT: yes(
        "model-free n-gram rows (opt-in speculation), one upstream window"
    ),
    F.KV_INT8: yes(
        "int8 rows dequantize through DequantKVCache for the upstream forward"
    ),
    F.SPLIT_INVARIANT_PREFILL: no(
        "the generic layer runs the model's own stock prefill: the split (padding to the stock floor) was measured and deleted, its warm TTFT cost was too high"
    ),
    F.REPLAY_SLOTS: no("no replay capture for upstream caches"),
    F.SLOT_DECODE: no(
        "rows keep their caches until a second row merges into a batch cache"
    ),
    F.LAZY_HEAD: no("the model's forward returns logits"),
    F.IDENTITY_LOGITS: yes(),
    F.PER_TOKEN_ROWS: no("prefill returns the logits of the prompt-ending span only"),
    F.FN_TRACE: no("Flash-Next telemetry only"),
    F.ROW_ADAPTERS: yes(
        "one model call per row, the row's own LoRA delta (round_driver/lora.py); text-model loads only: a VLM load builds no bank and refuses lora_adapter (engine.py _check_request_supported)"
    ),
    F.UPSTREAM_ROWS: yes("the model's own upstream forward per row"),
}

from ..manifest import Block as B
from ..manifest import Traits

_NONE = "the generic layer runs the model's own upstream forward per row"

BLOCKS: dict[B, Support] = {b: no(_NONE) for b in B}

# Jundot oQ2e GLM-5.3 checkpoints nest the linear-attention decay and f_a/f_b tensors under forget_gate and name
# the fused short conv conv1d; upstream mlx-vlm glm5_next wants them directly under self_attn / qkv_conv.conv.
CHECKPOINT_ALIASES: dict[str, CheckpointAliases] = {
    "glm5_next": CheckpointAliases(
        rules=(
            (
                r"\.self_attn\.forget_gate\.(A_log|dt_bias|f_a_proj|f_b_proj)\b",
                r".self_attn.\1",
            ),
            (r"\.self_attn\.conv1d\.weight$", ".self_attn.qkv_conv.conv.weight"),
            # the vision tower is stored as vision_model.* (upstream sanitize only maps model.visual.*)
            (r"^vision_model\.", "vision_tower."),
        ),
    ),
}

# glm5_next DSA layers cache (latent, indexer keys, pooled keys, expanded K/V) or (latent, expanded K/V): the
# expanded K/V (64 heads x 512 bf16 = 64 KiB per token per layer) is read by prefill only, decode attends the
# 512-wide latent. Always the last sub-cache.
PREFILL_ONLY_CACHES: dict[str, PrefillOnlyCaches] = {
    "glm5_next": PrefillOnlyCaches(slots=(-1,)),
}

# Families that run the generic layer but differ by declared data (prefix match on the config model_type).
TRAITS: dict[str, Traits] = {
    # Qwen3 embedding checkpoints: queries take an instruction prefix (selected by model name)
    "qwen3-embedding": Traits(
        name_hints=("qwen3-embedding",),
        embedding_instruction="Instruct: Retrieve web excerpts relevant to this question.\nQuery: ",
    ),
    # Inkling 2: every attention layer builds a dense additive relative-position mask [heads, chunk, context] (mlx-vlm's
    # banded_additive_mask) and a second copy when it appends the sink column: a 2048-token chunk against 131K keys is
    # 24 heads x 2048 x 131K x 2 B = 12.9 GB twice. The atom size bounds that transient (measured 11-30, see HANDOFF).
    "inkling": Traits(prefill_chunk=512),
    # GLM chat templates share the generic <tool_call> marker; the model name picks the GLM format
    "glm": Traits(name_hints=("glm",), tool_format="glm47"),
    # Qwen3.5: the backbone the Clef joint schema head is defined on (also covers qwen3_5_moe by prefix); its images
    # are keyed by content in the prefix cache
    "qwen3_5": Traits(joint_head=True, media_span_keys=True),
    # DeepSeek V4: the official 0731 chat encoder replaces the template and owns message shaping
    "deepseek_v4": Traits(chat_encoder="deepseek_v4_chat", adapt_messages=False),
    # Gemma 4: thinking off unless asked (its template opens a thought channel otherwise); assistant drafter
    "gemma4": Traits(
        thinking_default=False,
        name_hints=("gemma-4",),
        assistant_setting="YUNSHU_GEMMA4_ASSISTANT",
    ),
    # GLM-5.3: a one-layer MTP head (num_nextn_predict_layers=1): eh_proj / enorm / hnorm / norm + one decoder block
    "glm5_next": Traits(
        mtp_head=MtpHead(
            "glm5_next_mtp",
            rules=((r"^block\.", "mtp_block."), (r"^norm\.", "shared_head_norm.")),
        )
    ),
}


def single_image_only_types() -> tuple[str, ...]:
    """Config model_types whose processor takes one image per request (exact match)."""
    return (
        "glm_ocr",
        "phi3_v",
        "phi3.5_v",
        "florence2",
        "moondream1",
        "moondream2",
        "minicpmv",
        "minicpmv2",
        "llava_llama3",
        "paligemma",
    )
