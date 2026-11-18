"""Tool-call format names the streamer and the grammar key on: the names live here, the engine asks.

``tool_call_streamer`` asks which whole-message formats take their tool names as call prefixes; ``tool_call_grammar``
asks whether a tokenizer's name marks a family whose template carries no usable tool-call hint. Both lookups keep the
old exact semantics: the streamer tests the format name for equality, the grammar hint is a substring test on the
lower-cased ``name_or_path``.
"""

from __future__ import annotations

import re
from typing import Any

# Whole-message formats whose tool names are the call prefixes (the streamer's pythonic lookahead).
TABLE: dict[str, Any] = {
    "prefix_call_names": frozenset({"llama3_pythonic"}),
}

# Ordered (pattern, key): a lower-cased tokenizer ``name_or_path`` that contains "glm" has no template tool-call style.
HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile("glm"), "glm47"),
]
