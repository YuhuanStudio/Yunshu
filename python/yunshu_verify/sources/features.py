"""`feature:<id>@<column>` from path_matrix.json and `apicell:<feature>/<column>` from api_matrix.json."""

from __future__ import annotations

import json

from .. import REPO_ROOT
from ..items import Item

PM = "python/yunshu_engine/path_matrix.json"
AM = "python/yunshu_gateway/api_matrix.json"
WIRE_TEST = "tests/unit/test_api_parity_wire.py"


def _auto(cell: dict) -> tuple[str, str] | None:
    s = cell.get("s")
    why = cell.get("why", "")
    if s == "na":
        return ("na-by-design", why or "not applicable (matrix)")
    if s == "missing":
        owner = cell.get("owner", "?")
        return (
            "unimplemented-gap",
            f"{why} [owner {owner}, impact {cell.get('impact', '?')}]",
        )
    return None  # engaged / partial: needs a test


def extract_features() -> list[Item]:
    d = json.loads((REPO_ROOT / PM).read_text())
    items = []
    for fid, f in sorted(d["features"].items()):
        for col, cell in f["cells"].items():
            items.append(
                Item(
                    f"feature:{fid}@{col}",
                    "feature",
                    PM,
                    f"{cell['s']}: {f['what'][:80]}",
                    _auto(cell),
                )
            )
        for col, cell in d["modality_columns"].items():
            if col == "_doc":
                continue
            c = cell[fid]
            items.append(
                Item(
                    f"feature:{fid}@{col}", "feature", PM, f"{c['s']} ({col})", _auto(c)
                )
            )
        for col, cell in d["architecture_columns"].items():
            if col == "_doc":
                continue
            c = cell[fid]
            items.append(
                Item(
                    f"feature:{fid}@arch:{col}",
                    "feature",
                    PM,
                    f"{c['s']} (arch {col})",
                    _auto(c),
                )
            )
    for e in d["exclusions"]:
        items.append(
            Item(
                f"exclusion:{e['id']}",
                "exclusion",
                PM,
                f"{e['a']} x {e['b']} ({e['kind']})",
            )
        )
    return items


def extract_apicells() -> list[Item]:
    d = json.loads((REPO_ROOT / AM).read_text())
    wire = (REPO_ROOT / WIRE_TEST).read_text()
    items = []
    for fid, f in sorted(d["features"].items()):
        for col, cell in f["cells"].items():
            probe = cell.get("probe")
            legacy: tuple[str, ...] = ()
            if cell.get("s") in ("engaged", "partial") and probe and probe in wire:
                legacy = (f"legacy:unit.api_parity_wire.{probe}",)
            items.append(
                Item(
                    f"apicell:{fid}/{col}",
                    "apicell",
                    AM,
                    f"{cell.get('s')}: {f['what'][:80]}",
                    _auto(cell),
                    legacy,
                )
            )
    return items
