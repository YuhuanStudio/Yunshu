"""The result store keeps a run's coverage as a set plus the non-default rows, not one row per manifest item; every answer is unchanged."""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from yunshu_common import coverage_view as cv
from yunshu_verify import report
from yunshu_verify.store import ResultStore
from yunshu_verify.store.schema import TABLES

ITEMS = 300


def _rep(n=ITEMS, excluded_every=3, mapped_every=50):
    status, cells = {}, {}
    for i in range(n):
        item = f"route:GET /r{i}"
        if i % excluded_every == 0:
            status[item] = "excluded"
        elif i % mapped_every == 1:
            status[item] = "mapped"
            cells[item] = [f"cell{i}"]
        else:
            status[item] = "unmapped"
    return SimpleNamespace(status=status, cells=cells)


def _naive(rep, by_cell):
    """The per-item statuses the store held before coverage sets."""
    out = {}
    for item, st in rep.status.items():
        if st == "mapped":
            ran = [s for c in rep.cells[item] for s in by_cell.get(c, [])]
            out[item] = next((w for w in report.WORST if w in ran), "NOT_RUN")
        else:
            out[item] = "EXCLUDED" if st == "excluded" else "NOT_RUN"
    return out


def _write_run(store, rid, rep, by_cell, started):
    store.append(rid, {"t": "run", "run_id": rid, "started": started, "tier": "t"})
    for e in report.coverage_events(rid, rep, by_cell):
        store.append(rid, e)


def test_a_run_stores_only_non_default_rows_and_answers_are_unchanged(tmp_path):
    store = ResultStore(tmp_path)
    rep = _rep()
    expect = {}
    for k in range(5):
        by_cell = {
            f"cell{i}": ["PASS" if (i + k) % 2 else "FAIL"]
            for i in range(ITEMS)
            if i % 50 == 1 and (i + k) % 3
        }
        _write_run(store, f"r{k}", rep, by_cell, float(k))
        expect[f"r{k}"] = _naive(rep, by_cell)
    rows = store.db.execute("SELECT COUNT(*) FROM coverage").fetchone()[0]
    assert rows <= 5 * (ITEMS // 50 + 1)  # old: 5 * 300 rows
    # one manifest, one set
    assert (
        store.db.execute("SELECT COUNT(DISTINCT set_id) FROM coverage_runs").fetchone()[
            0
        ]
        == 1
    )
    for rid, want in expect.items():
        assert cv.run_statuses(store.db, rid) == want
        counts = {}
        for s in want.values():
            counts[s] = counts.get(s, 0) + 1
        assert cv.run_counts(store.db, rid) == counts
    # the event file holds the set's id, not its 300 items
    ev = (tmp_path / "runs" / "r0" / "events.jsonl").read_text()
    assert len(ev) < 4000 and "coverage_defaults" in ev


def test_reindex_rebuilds_the_same_answers(tmp_path):
    store = ResultStore(tmp_path)
    rep = _rep()
    _write_run(store, "r0", rep, {"cell1": ["PASS"]}, 1.0)
    before = cv.run_statuses(store.db, "r0")
    store.reindex()
    assert (
        cv.run_statuses(store.db, "r0") == before and before["route:GET /r1"] == "PASS"
    )


def _legacy_store(root, rep, runs):
    (root / "runs").mkdir(parents=True)
    db = sqlite3.connect(root / "index.sqlite")
    for name, cols in TABLES.items():
        if not name.startswith("coverage_"):
            db.execute(f"CREATE TABLE {name} ({cols})")
    for rid, started, by_cell in runs:
        db.execute("INSERT INTO runs (run_id, started) VALUES (?,?)", (rid, started))
        for item, st in _naive(rep, by_cell).items():
            db.execute(
                "INSERT INTO coverage VALUES (?,?,?,?)",
                (rid, item, st, json.dumps(rep.cells.get(item, []))),
            )
    db.commit()
    db.close()


def test_a_store_in_the_old_layout_is_folded_with_the_same_answers(tmp_path):
    rep = _rep()
    runs = [
        ("a", 1.0, {"cell1": ["PASS"]}),
        ("b", 2.0, {"cell1": ["FAIL"], "cell51": ["N/A"]}),
        ("c", 3.0, {}),
    ]
    _legacy_store(tmp_path, rep, runs)
    store = ResultStore(tmp_path)
    for rid, _, by_cell in runs:
        assert cv.run_statuses(store.db, rid) == _naive(rep, by_cell)
    # only the measured / N/A rows are left
    assert store.db.execute("SELECT COUNT(*) FROM coverage").fetchone()[0] <= 3
    assert (
        store.db.execute(
            "SELECT value FROM meta WHERE key='coverage_layout'"
        ).fetchone()[0]
        == "sets"
    )
    store.close()
    ResultStore(tmp_path).close()  # opening again changes nothing


def test_readers_still_answer_on_an_index_without_sets(tmp_path):
    db = sqlite3.connect(tmp_path / "x.sqlite")
    db.execute(
        "CREATE TABLE coverage (run_id TEXT, item_id TEXT, status TEXT, cell_ids TEXT)"
    )
    db.executemany(
        "INSERT INTO coverage VALUES ('r', ?, ?, '[]')",
        [("a", "PASS"), ("b", "NOT_RUN")],
    )
    assert cv.run_statuses(db, "r") == {"a": "PASS", "b": "NOT_RUN"} and cv.run_counts(
        db, "r"
    ) == {"PASS": 1, "NOT_RUN": 1}


@pytest.mark.parametrize("n", [100, 400])
def test_rows_per_run_do_not_grow_with_the_manifest(tmp_path, n):
    store = ResultStore(tmp_path / str(n))
    _write_run(store, "r", _rep(n * 10), {"cell1": ["PASS"]}, 1.0)
    # mapped items only
    assert (
        store.db.execute("SELECT COUNT(*) FROM coverage").fetchone()[0]
        <= 1 + n * 10 // 50
    )


def test_reindex_with_a_missing_coverage_set_fails_and_leaves_the_index_untouched(
    tmp_path,
):
    store = ResultStore(tmp_path)
    _write_run(store, "r0", _rep(), {"cell1": ["PASS"]}, 1.0)
    before = cv.run_statuses(store.db, "r0")
    runs_before = store.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    for f in (tmp_path / "coverage_sets").glob("*.json"):
        f.unlink()
    with pytest.raises(FileNotFoundError, match="index unchanged"):
        store.reindex()
    assert (
        store.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == runs_before == 1
    )
    assert cv.run_statuses(store.db, "r0") == before


def test_reindex_rolls_back_when_ingest_fails_midway(tmp_path):
    store = ResultStore(tmp_path)
    _write_run(store, "r0", _rep(), {"cell1": ["PASS"]}, 1.0)
    before = cv.run_statuses(store.db, "r0")
    # sorts before r0, so the tables are already emptied when it fails
    (tmp_path / "runs" / "a0").mkdir()
    (tmp_path / "runs" / "a0" / "events.jsonl").write_text(
        json.dumps({"t": "no_such_event"}) + "\n"
    )
    with pytest.raises(KeyError):
        store.reindex()
    assert cv.run_statuses(store.db, "r0") == before


def _meta(store, key):
    return store.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()


def test_a_locked_vacuum_does_not_crash_open_and_is_retried_on_the_next_open(
    tmp_path, monkeypatch
):
    rep = _rep()
    runs = [("a", 1.0, {"cell1": ["PASS"]}), ("b", 2.0, {})]
    _legacy_store(tmp_path, rep, runs)
    calls = []

    def locked(self):
        calls.append(1)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ResultStore, "_vacuum", locked, raising=False)
    store = ResultStore(tmp_path)  # must not raise
    assert (
        _meta(store, "coverage_layout")
        and _meta(store, "coverage_vacuum") == ("pending",)
        and calls == [1]
    )
    for rid, _, by_cell in runs:
        assert cv.run_statuses(store.db, rid) == _naive(rep, by_cell)
    store.close()
    monkeypatch.undo()
    store = ResultStore(tmp_path)  # the pending vacuum runs now and clears the marker
    assert _meta(store, "coverage_vacuum") is None and _meta(store, "coverage_layout")


def test_migration_is_one_transaction_flag_commits_with_the_fold(tmp_path, monkeypatch):
    from yunshu_verify.store import coverage_sets

    rep = _rep()
    _legacy_store(tmp_path, rep, [("a", 1.0, {"cell1": ["PASS"]})])
    real = coverage_sets.compress_legacy

    def boom(db):
        real(db)
        raise RuntimeError("crash after the fold")

    monkeypatch.setattr(coverage_sets, "compress_legacy", boom)
    with pytest.raises(RuntimeError):
        ResultStore(tmp_path)
    monkeypatch.undo()
    # nothing half-applied: the fold is redone and answers are intact
    store = ResultStore(tmp_path)
    assert cv.run_statuses(store.db, "a") == _naive(rep, {"cell1": ["PASS"]})
