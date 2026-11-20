"""Cells per verification cost tier and the catalog models that can run each tier (CPU only, no MLX import)."""

from __future__ import annotations

from . import coverage as cov
from .sources.models import load_catalog

TIERS = (
    0,
    1,
    2,
)  # 0 CPU in-process, 1 a tiny random-weight checkpoint, 2 the real model


def _can_run(row: dict, cell, cost: int) -> bool:
    if "tiny" in row.get("traits", ()) and cost > 1:
        return False  # a tiny checkpoint runs only the cost 0 and 1 cells
    return set(cell.requires) <= set(row.get("traits", ()))


def table() -> list[dict]:
    cells = cov.load_specs()
    catalog = load_catalog()
    out = []
    for cost in TIERS:
        tier_cells = [c for c in cells if c.cost == cost]
        models = sorted(
            row["id"]
            for row in catalog
            if any(_can_run(row, c, cost) for c in tier_cells)
        )
        out.append(
            {
                "cost": cost,
                "cells": len(tier_cells),
                "server_cells": sum(1 for c in tier_cells if "server" in c.target),
                "models": models,
            }
        )
    return out


def render(rows: list[dict]) -> list[str]:
    lines = [f"{'tier':<6}{'cells':>7}{'server':>8}  models"]
    for r in rows:
        models = ", ".join(r["models"]) if r["models"] else "-"
        lines.append(f"{r['cost']:<6}{r['cells']:>7}{r['server_cells']:>8}  {models}")
    return lines
