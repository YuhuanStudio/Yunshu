"""deleted_tools.toml: every deleted check script is gone, has a disposition and a reason, and no row or baseline entry still names it."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import PACKAGE_DIR  # noqa: E402

ROWS = tomllib.loads((PACKAGE_DIR / "deleted_tools.toml").read_text())["deleted"]
KINDS = {"command", "dropped"}


def test_every_row_has_a_known_kind_a_replacement_and_a_reason():
    names = [r["name"] for r in ROWS]
    assert names and len(names) == len(set(names))
    for r in ROWS:
        assert r["kind"] in KINDS, r
        assert r["where"].strip() and r["why"].strip(), r


def _still_there(script: str) -> bool:
    return (ROOT / script).exists()


def test_deleted_scripts_are_gone():
    for r in ROWS:
        assert not _still_there(r["script"]), r["script"]


def test_a_present_script_is_reported_as_present():  # negative control
    assert _still_there("scripts/dev/gpuq.py")


def test_no_parity_or_baseline_row_still_names_a_deleted_item():
    parity = (PACKAGE_DIR / "parity.toml").read_text()
    ids = set(json.loads((PACKAGE_DIR / "baseline.json").read_text())["ids"])
    for r in ROWS:
        assert f'legacy = "{r["name"]}"' not in parity, r["name"]
        assert f"legacy:{r['name']}" not in ids, r["name"]
