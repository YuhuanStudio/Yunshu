"""The unit of the coverage manifest: one thing that must be verified."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Item:
    id: str  # "<kind>:<name>", unique across the manifest
    kind: str  # the source family, see sources/__init__.py
    source: str  # repo-relative file the item comes from
    detail: str = ""  # one line of context shown in reports
    # Excluded by the source itself (a matrix cell marked na, a documented gap): (exclusion kind, reason).
    auto_exclusion: tuple[str, str] | None = None
    # Existing checks that cover the item today (ids of `legacy:` items); removed with the old tool.
    legacy_cover: tuple[str, ...] = field(default=())
    # Attributes a spec may filter on (`where` / `where_not`), e.g. a setting's category.
    facets: tuple[tuple[str, str], ...] = field(default=())

    @property
    def kind_name(self) -> str:
        return self.id.split(":", 1)[0]


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """`*` matches anything, `?` one character; every other character is literal (ids hold `{}` and `[]`)."""
    out = []
    for ch in pattern:
        out.append(".*" if ch == "*" else "." if ch == "?" else re.escape(ch))
    return re.compile("".join(out) + r"\Z", re.DOTALL)
