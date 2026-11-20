from yunshu_verify import coverage as cov
from yunshu_verify import tiers
from yunshu_verify.sources.models import load_catalog


def _rows():
    return {r["cost"]: r for r in tiers.table()}


def test_tier_counts_match_real_specs():
    cells = cov.load_specs()
    rows = _rows()
    inproc_only = [c for c in cells if set(c.target) == {"inproc"}]
    assert rows[0]["cells"] == len(inproc_only)
    assert rows[1]["cells"] == sum(1 for c in cells if c.cost == 1)
    assert rows[2]["cells"] == sum(1 for c in cells if c.cost == 2)
    assert rows[0]["server_cells"] == sum(
        1 for c in cells if c.cost == 0 and "server" in c.target
    )


def test_tiny_flashnext_runs_tier1_never_tier2():
    rows = _rows()
    assert "tiny-flashnext" in rows[1]["models"]
    assert "tiny-flashnext" not in rows[2]["models"]


def test_render_has_one_row_per_tier():
    lines = tiers.render(tiers.table())
    assert len(lines) == 1 + len(tiers.TIERS)
    assert lines[0].split()[0] == "tier"
    assert [line.split()[0] for line in lines[1:]] == ["0", "1", "2"]


def test_models_are_catalog_ids():
    ids = {r["id"] for r in load_catalog()}
    for row in tiers.table():
        assert set(row["models"]) <= ids
