"""The settings that change the numbers a prefix-cache checkpoint holds, and how each reaches its key.

A checkpoint written under one arithmetic must never be restored under another. ``tests/unit/test_apc_key_inputs.py``
fails when a setting described as lossy is in neither table, and when the key gains or loses an input."""

from __future__ import annotations

from yunshu_engine import settings

# setting -> the values that leave the numbers as they are; any other value is part of the key (B-144)
KEYED_WHEN_SET: dict[str, tuple] = {
    "YUNSHU_QUANT_MODE": ("",),  # weights quantized in memory: every K/V differs
    "YUNSHU_MLX_INT8_QMM": ("off",),  # int8 activations in prefill
    "YUNSHU_SDPA_CHUNK": (False,),  # about one bf16 ulp on long prefills
    # a lossy warm hit puts dequantized K/V under every later checkpoint of that conversation
    "YUNSHU_APC_WARM": ("off", "lossless"),
    # weights quantized in memory by bits and group size: the files, and so the fingerprint, stay the same
    "YUNSHU_QUANT_CONFIG": (None, ""),
    # how much of the FFN, and which prompt steps, the ANE takes: the kernel id only says that it takes some
    "YUNSHU_ANE_FFN_SHARE": (None,),
    "YUNSHU_ANE_FFN_MIN_ROWS": (None,),
}

# the others, and where they reach the key (or why they need not)
KEYED_ELSEWHERE: dict[str, str] = {
    "YUNSHU_KV_PRECISION": "engine fingerprint extra kv_precision",
    "YUNSHU_ESTREAM_PRUNE_COVERAGE": "engine fingerprint extra estream_prune",
    "YUNSHU_ESTREAM_PRUNE_MODE": "engine fingerprint extra estream_prune_mode",
    "YUNSHU_ESTREAM_PRUNE_CRITERION": "engine fingerprint extra estream_prune_criterion",
    "YUNSHU_DECODE_ATTN_QUANT": "the family hooks, fingerprint_extra",
    "YUNSHU_YARN_FACTOR": "engine fingerprint extra yarn_factor (the Qwen3.5 family hook: the only family that declares extend_context)",
    "YUNSHU_BF16_ACTIVATIONS": 'round driver key, ":narrow-norms" (RoundDriver, norm_dtype.narrowed)',
    "YUNSHU_ANE_FFN_SPLIT": "prefill kernel id (ane_ffn_runtime.kernel_suffix)",
    "YUNSHU_APC_DISK_ENCODING": "storage only, never lossy",
    "YUNSHU_AUX_PLACEMENT": "non-LLM engines; they keep no prefix cache",
    # image_quantize_bits (image_pipeline.py) narrows a picture checkpoint's own weights as it loads; the picture
    # engine writes no prefix cache, and the VLM's vision tower is a separate load that never reads it
    "YUNSHU_IMAGE_QUANTIZE": "picture generation (mflux); it keeps no prefix cache",
}


def numeric_settings_key() -> dict[str, str]:
    """The non-default entries: empty by default, so existing namespaces stay."""
    return {
        name: str(value)
        for name, neutral in KEYED_WHEN_SET.items()
        if (value := settings.get(name)) not in neutral
    }
