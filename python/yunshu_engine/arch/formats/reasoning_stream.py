"""Think-channel marker pairs for the static (complete-text) reasoning split.

``TABLE`` maps a family to its ``(open, close)`` marker regexes, in the order the static split tries them. The
split wraps each pair as ``open + "(.*?)" + close + "(.*)"`` (DOTALL, anchored at the start of the text) and takes
the first pair that matches; ``yunshu_gateway.streaming.extract_thinking`` asks here instead of naming the family.
The marker sources are kept byte-identical to the old module-level pattern.
"""

from __future__ import annotations

import re
from typing import Any

HINTS: list[tuple[re.Pattern, str]] = []

TABLE: dict[str, Any] = {
    "gemma4": (r"<start_think\s*/?\s*>", r"</end_think\s*/?\s*>"),
}
