"""Cost guard: a T1 cell (cost 1) runs on a tiny random-weight checkpoint, so it must be a cheap structural server cell whose
traits a tiny row carries; a T0 cell (cost 0) is in-process only; every tiny catalog row lives under tiny/ and runs on m3."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import session  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

CELLS = load_cells()
CATALOG = session.load_catalog()
TINY_ROWS = [r for r in CATALOG if "tiny" in r.get("traits", [])]
TINY_TRAITS = {t for r in TINY_ROWS for t in r.get("traits", [])}


def test_every_cost_1_cell_is_a_cheap_structural_server_cell_a_tiny_can_run():
    t1 = [c for c in CELLS if c.cost == 1]
    assert t1, "the guard must see the T1 cells"
    for c in t1:
        assert "server" in c.target, f"{c.id}: a cost 1 cell runs on a server"
        assert c.est_s <= 300, f"{c.id}: a cost 1 cell is under 300 s (est_s {c.est_s})"
        for trait in c.requires:
            assert any(trait in r.get("traits", []) for r in TINY_ROWS), (
                f"{c.id}: trait {trait!r} is on no tiny catalog row"
            )


def test_every_cost_0_cell_is_in_process_only():
    for c in CELLS:
        if c.cost == 0:
            assert set(c.target) == {"inproc"}, (
                f"{c.id}: a cost 0 cell targets only inproc, not {c.target}"
            )


def test_every_tiny_catalog_row_lives_under_tiny_and_runs_on_m3():
    assert TINY_ROWS, "the catalog must carry tiny rows for the T1 cells"
    for r in TINY_ROWS:
        assert str(r.get("dir", "")).startswith("tiny/"), (
            f"{r['id']}: a tiny row's dir starts with tiny/"
        )
        assert "m3" in r.get("devices", []), f"{r['id']}: a tiny row runs on m3"


def test_a_cell_that_requires_the_tiny_trait_is_declared_cost_1():
    for c in CELLS:
        if "tiny" in c.requires:
            assert c.cost == 1, (
                f"{c.id}: a tiny-only check is cost 1, never charged as T2"
            )
    assert TINY_TRAITS, "the tiny trait is on at least one catalog row"


def test_every_restart_case_cell_has_two_phases():
    """A restart_case with one phase is rejected only when the cell runs (a GPU job found prefix_hit_engaged so): check every spec file on the CPU."""
    import tomllib
    from pathlib import Path

    specs = Path(__file__).resolve().parents[2] / "python" / "yunshu_verify" / "specs"
    bad = []
    for f in sorted(specs.glob("*.toml")):
        for cid, cell in (tomllib.loads(f.read_text()).get("cell") or {}).items():
            if cell.get("kind") == "restart_case" and len(cell.get("phases") or []) < 2:
                bad.append(f"{f.name}:{cid}")
    assert not bad, bad
