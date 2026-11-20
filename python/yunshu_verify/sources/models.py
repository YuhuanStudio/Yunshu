"""`model:<id>` from the model catalog (catalog/models.toml); the catalog is data owned by this package."""

from __future__ import annotations

import tomllib
from typing import Any, cast

from .. import PACKAGE_DIR
from ..items import Item

CATALOG = PACKAGE_DIR / "catalog" / "models.toml"
REQUIRED = ("id", "name", "engine", "family", "devices")
NIGHTLY_DAYS = (
    "mon",
    "tue",
    "wed",
    "thu",
    "fri",
    "sat",
    "sun",
)  # `nightly_days` tags (Monday first, as date.weekday())


def load_catalog() -> list[dict]:
    rows = tomllib.loads(CATALOG.read_text(encoding="utf-8")).get("model", [])
    for extra in sorted(
        CATALOG.parent.glob("tiny_*.toml")
    ):  # one fragment per tiny architecture (a builder owns its row; no shared edit)
        rows += tomllib.loads(extra.read_text(encoding="utf-8")).get("model", [])
    ids = set()
    for r in rows:
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise ValueError(f"catalog entry {r.get('id', r)} lacks {missing}")
        if r["id"] in ids:
            raise ValueError(f"duplicate catalog id {r['id']}")
        ids.add(r["id"])
        days = r.get("nightly_days")
        if days is not None and (
            not r.get("nightly") or any(d not in NIGHTLY_DAYS for d in days)
        ):
            raise ValueError(
                f"catalog entry {r['id']}: nightly_days needs nightly = true and tags from {NIGHTLY_DAYS}"
            )
    return cast("list[dict[str, Any]]", rows)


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
