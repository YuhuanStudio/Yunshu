"""`model:<id>` from the model catalog (catalog/models.toml); the catalog is data owned by this package."""

from __future__ import annotations

import tomllib

from .. import PACKAGE_DIR
from ..items import Item

CATALOG = PACKAGE_DIR / "catalog" / "models.toml"
REQUIRED = ("id", "name", "engine", "family", "devices")


def load_catalog() -> list[dict]:
    rows = tomllib.loads(CATALOG.read_text(encoding="utf-8")).get("model", [])
    ids = set()
    for r in rows:
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise ValueError(f"catalog entry {r.get('id', r)} lacks {missing}")
        if r["id"] in ids:
            raise ValueError(f"duplicate catalog id {r['id']}")
        ids.add(r["id"])
    return rows


def extract() -> list[Item]:
    return [
        Item(
            f"model:{r['id']}",
            "model",
            "python/yunshu_verify/catalog/models.toml",
            f"{r['engine']}/{r['family']} on {','.join(r['devices'])}",
            facets=(("loadable", "true" if r.get("dir") else "false"),),
        )
        for r in load_catalog()
    ]
