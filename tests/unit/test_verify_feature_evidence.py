"""MS-147: every feature item that a cell covers has a row in the tracked evidence table; a new feature without a cell fails the coverage guard."""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import coverage, manifest  # noqa: E402
from yunshu_verify import feature_evidence as fe


def test_table_matches_the_manifest():
    now, table = fe.mapped_features(), fe.load()
    assert set(now) == set(table), (
        f"regenerate with `python -m yunshu_verify.feature_evidence write`: add {sorted(set(now) - set(table))}, drop {sorted(set(table) - set(now))}"
    )
    for item, row in table.items():
        assert row["cells"] == now[item], f"{item}: cells moved, regenerate the table"
        assert (row["evidence"] == "real") == bool(row["models"]), item
        assert not any(m.lower().startswith("tiny") for m in row["models"]), item


def test_a_new_feature_without_a_cell_fails_the_guard():
    items = dict(manifest.build())
    feat = next(
        i
        for i in items.values()
        if i.id.startswith("feature:") and i.auto_exclusion is None
    )
    ghost = replace(feat, id="feature:brand_new_untested_thing@batch")
    items[ghost.id] = ghost
    rep = coverage.evaluate_repo(items)
    assert any("brand_new_untested_thing" in p for p in rep.problems), rep.problems[:3]


def test_real_models_ignores_tiny_and_other_statuses(tmp_path):
    import sqlite3

    db = tmp_path / "i.sqlite"
    c = sqlite3.connect(db)
    c.execute("create table cells (cell_id, model, status)")
    c.executemany(
        "insert into cells values (?,?,?)",
        [
            ("a", "tiny-qwen35", "PASS"),
            ("a", "qwen3.8-27b", "FAIL"),
            ("a", "gemma-4", "PASS"),
            ("b", "qwen3.8-27b", "PASS"),
        ],
    )
    c.commit()
    c.close()
    assert fe.real_models(str(db), ["a"]) == ["gemma-4"]
    assert fe.real_models(str(db), []) == []
    assert fe.real_models(None, ["a"]) == []
