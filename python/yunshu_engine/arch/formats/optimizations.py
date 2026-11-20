"""Family-keyed optimization data: declared RoPE scaling names and warmup prompts per family.

``model_optimizations`` reads both tables through ``formats.table("optimizations")``.
"""

from __future__ import annotations

from typing import Any

# Declared ``rope_scaling`` type -> RopeScalingType value (names as the model configs declare them).
ROPE_SCALING: dict[str, str] = {
    "linear": "linear",
    "dynamic": "dynamic_ntk",
    "dynamic_ntk": "dynamic_ntk",
    "ntk": "dynamic_ntk",
    "yarn": "yarn",
    "longrope": "longrope",
    "llama3": "llama3",
    "su": "llama3",
    "longrope_scaling": "longrope",
}

# Warmup prompts per model family; "generic" is the fallback.
WARMUP_FAMILIES: dict[str, list[str]] = {
    "qwen": [
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>",
        "<|im_start|>user\nHello<|im_end|>",
    ],
    "llama": [
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\nYou are a helpful assistant.<|eot_id|>",
    ],
    "deepseek": [
        "<｜begin▁of▁sentence｜>",
    ],
    "gemma": [
        "<start_of_turn>user\nHello<end_of_turn>",
    ],
    "generic": [
        "Hello",
    ],
}

TABLE: dict[str, Any] = {
    "ROPE_SCALING": ROPE_SCALING,
    "WARMUP_FAMILIES": WARMUP_FAMILIES,
}
