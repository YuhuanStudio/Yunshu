"""Model-family names from a model name (the label ``get_model_capabilities`` reports).

``HINTS`` is ordered: the first pattern that matches the lower-cased model name picks the label; ``TABLE`` is empty (the label is the key).
"""

from __future__ import annotations

import re
from typing import Any

HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile("deepseek"), "deepseek"),
    (re.compile("qwen"), "qwen"),
    (re.compile("gemma"), "gemma"),
    (re.compile("llama"), "llama"),
    (re.compile("glm"), "glm"),
    (re.compile("mistral|mixtral"), "mistral"),
    (re.compile("phi"), "phi"),
]
TABLE: dict[str, Any] = {}
