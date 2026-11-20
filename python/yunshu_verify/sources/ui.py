"""`ui:page/<p>` and `ui:api/<file>.<function>` from the console source."""

from __future__ import annotations

import re
from typing import cast

from .. import REPO_ROOT
from ..items import Item
from . import read

ROUTE = "frontend/src/route.ts"


def extract() -> list[Item]:
    items = []
    m = re.search(r"export const PAGES = \[(.*?)\] as const", read(ROUTE), re.S)
    for page in re.findall(r'"([a-z]+)"', cast("re.Match[str]", m).group(1)):
        items.append(Item(f"ui:page/{page}", "ui", ROUTE, "console hash route"))
    src = REPO_ROOT / "frontend/src"
    for f in sorted(src.glob("admin-*-api.ts")):
        for fn in re.findall(r"^export (?:async )?function (\w+)", f.read_text(), re.M):
            items.append(
                Item(
                    f"ui:api/{f.stem}.{fn}",
                    "ui",
                    f"frontend/src/{f.name}",
                    "console admin client function",
                )
            )
    return items
