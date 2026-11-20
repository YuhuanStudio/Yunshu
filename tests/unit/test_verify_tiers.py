"""Nightly is opt-in: a cell that does not state `tiers` is never in the nightly tier (its time budget is fixed, so a new cell must not join it by default);
a cell in nightly says so in its own `tiers`."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import spec  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

BASE = {"covers": ["route:GET /x"], "level": "L1", "kind": "http_case", "est_s": 5}


def test_a_new_cell_without_tiers_is_not_in_nightly():
    c = parse_cell("c", {**BASE, "target": ["inproc"]}, "t.toml")
    assert "nightly" not in c.tiers and set(c.tiers) == {"quick", "merge", "release"}
    s = parse_cell("s", {**BASE, "target": ["server"]}, "t.toml")
    assert "nightly" not in s.tiers and "bringup" in s.tiers


def test_a_cell_names_nightly_to_join_it():
    c = parse_cell(
        "c", {**BASE, "target": ["server"], "tiers": ["merge", "nightly"]}, "t.toml"
    )
    assert c.tiers == ("merge", "nightly")


def test_every_shipped_cell_in_nightly_states_tiers_itself():
    implicit = []
    for f in sorted(spec.SPEC_DIR.glob("*.toml")):
        for name, raw in (
            tomllib.loads(f.read_text(encoding="utf-8")).get("cell", {}).items()
        ):
            if "tiers" not in raw and "nightly" in parse_cell(name, raw, f.name).tiers:
                implicit.append(f"{f.name}:{name}")
    assert not implicit, implicit


def test_the_default_tier_set_has_no_nightly():
    assert "nightly" not in spec.DEFAULT_TIERS
