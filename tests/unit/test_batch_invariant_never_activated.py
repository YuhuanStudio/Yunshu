"""Isolation rows A5 / A6: kernels/batch_invariant routes through the invariant kernels only while ``_STATE["active"]``.
Every family load turns it off (serving_kernels) and nothing in production turns it on; this pins that."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python"
ON = re.compile(r"set_active\(\s*True\s*\)|_STATE\[\"active\"\]\s*=\s*True")


def test_no_production_code_activates_the_invariant_routes():
    hits = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*.py")
        if ON.search(p.read_text())
    ]
    assert hits == [], hits


def test_a_family_load_turns_them_off():
    src = (ROOT / "yunshu_engine" / "serving_kernels.py").read_text()
    assert "set_active(False)" in src
