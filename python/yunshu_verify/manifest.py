"""Build the coverage manifest: every item from every source, ids unique, sorted."""

from __future__ import annotations

from collections import Counter

from .items import Item
from .sources import cli_tree, engines, features, legacy, models, routes, settings, ui

# One entry per source family; the order is the order of reports.
SOURCES = {
    "setting": settings.extract,
    "feature": features.extract_features,
    "apicell": features.extract_apicells,
    "route": routes.extract,
    "cli": cli_tree.extract,
    "engine": engines.extract_engine_kinds,
    "arch": engines.extract_arch,
    "pipeline": engines.extract_pipelines,
    "kernel": engines.extract_kernels,
    "ui": ui.extract,
    "model": models.extract,
    "legacy": legacy.extract,
}


def build() -> dict[str, Item]:
    items: dict[str, Item] = {}
    for fn in SOURCES.values():
        for it in fn():
            if it.id in items:
                raise ValueError(f"duplicate manifest id {it.id}")
            items[it.id] = it
    # `exclusion:` items come from the feature source; they are reported under their own heading.
    return items


def kind_of(item: Item) -> str:
    return item.kind


def counts(items: dict[str, Item]) -> Counter:
    return Counter(i.kind for i in items.values())
