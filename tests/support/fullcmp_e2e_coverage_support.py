"""Shared helpers of test_fullcmp_e2e_coverage.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import sys
from pathlib import Path

from tests.support.harness_path import harness_path

SCRIPTS = harness_path()

sys.path.insert(0, str(SCRIPTS))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))

# Phase names of the manifest and of the smoke rows: smoke calls the follow-up "turn2".
PHASE_NAMES = {"turn2": "fu"}


def cell_type_key(row: dict) -> str:
    """Canonical cell type of one manifest row. Dimensions: part, kind (sweep:prompt kind), phase,
    conc, turns, cache_state, thinking, media, sampling, profile. ctx and the model are not
    dimensions: a 1K and a 32K cell of the same shape are one type."""
    if row.get("table") == "behaviour":
        return f"part=behaviour;check={row['check']}"
    conc = int(row.get("conc") or 1)
    phases = [PHASE_NAMES.get(p, p) for p in (row.get("phases") or [])]
    if "warm" in phases:
        cache = "prefix-hit"
    elif "restart" in phases:
        cache = "restart-disk"
    else:
        cache = "cold"
    fields = {
        "part": "conc" if conc > 1 else "decode",
        "kind": f"{row.get('sweep')}:{row.get('prompt_kind')}",
        "phase": "+".join(phases) or "-",
        "conc": conc,
        "turns": row.get("turns") or "single",
        "cache_state": cache,
        "thinking": row.get("thinking") or "off",
        "media": row.get("media") or "none",
        "sampling": row.get("sampling") or "greedy",
        "profile": "timed",
    }
    return ";".join(f"{k}={v}" for k, v in fields.items())


def profile_type_key(row: dict) -> str:
    """The layer-2 profile rep of the same cell (fullcmp_run --profile-rep)."""
    return cell_type_key(row).replace("profile=timed", "profile=rep")
