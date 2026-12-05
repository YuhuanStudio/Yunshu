"""The result index: a per-run or per-cell lookup does not scan every stored metric; /qa/trends cuts each series in SQL."""

import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import admin_qa
from yunshu_verify.store import ResultStore

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

CELLS, PER_CELL = 4, 5


def _fill(root, n):
    store = ResultStore(root)
    db = store.db
    db.executemany(
        "INSERT INTO runs (run_id, tier, started) VALUES (?,?,?)",
        [(f"r{i:05d}", "ab", float(i)) for i in range(n)],
    )
    db.executemany(
        "INSERT INTO sessions (session_id, run_id) VALUES (?,?)",
        [(f"s{i:05d}", f"r{i:05d}") for i in range(n)],
    )
    db.executemany(
        "INSERT INTO cells (run_id, cell_id, model, variant, status) VALUES (?,?,?,?,?)",
        [
            (f"r{i:05d}", f"c{c}", "m", "v", "PASS")
            for i in range(n)
            for c in range(CELLS)
        ],
    )
    db.executemany(
        "INSERT INTO metrics (run_id, cell_id, name, value, kind) VALUES (?,?,?,?,?)",
        [
            (f"r{i:05d}", f"c{c}", f"x{k}", float(i), "speed")
            for i in range(n)
            for c in range(CELLS)
            for k in range(PER_CELL)
        ],
    )
    db.commit()
    store.close()


def _steps(db, sql, *args):
    count = [0]
    db.set_progress_handler(lambda: count.__setitem__(0, count[0] + 1), 1)
    db.execute(sql, args).fetchall()
    db.set_progress_handler(None, 0)
    return count[0]


@pytest.mark.parametrize("n", [50, 200, 800])
def test_lookups_do_not_scan_every_metric(tmp_path, n):
    _fill(tmp_path, n)
    db = sqlite3.connect(tmp_path / "index.sqlite")
    mid = f"r{n // 2:05d}"
    by_run = _steps(
        db, "SELECT * FROM metrics WHERE run_id=? AND cell_id LIKE 'c%'", mid
    )
    by_cell = _steps(db, "SELECT * FROM metrics WHERE cell_id=? AND name=?", "c1", "x1")
    sessions = _steps(db, "SELECT * FROM sessions WHERE run_id=?", mid)
    # old: one step per stored metric row, n * 20 and up
    assert by_run <= 20 * CELLS * PER_CELL + 200
    assert by_cell <= 20 * n + 200 and sessions <= 200  # the cell's own rows (n) only


@pytest.mark.parametrize("n", [50, 200, 800])
def test_trends_loads_only_the_newest_points_of_each_series(tmp_path, monkeypatch, n):
    _fill(tmp_path, n)
    monkeypatch.setenv("YUNSHU_VERIFY_RESULTS", str(tmp_path))
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(admin_qa.router, prefix="/v1")
    loaded = []
    real = admin_qa._rows

    def counting(db, sql, *args):
        out = real(db, sql, *args)
        loaded.append(len(out))
        return out

    monkeypatch.setattr(admin_qa, "_rows", counting)
    data = TestClient(app).get("/v1/yunshu/qa/trends?limit=10").json()["data"]
    assert len(data) == CELLS * PER_CELL and all(len(s["points"]) == 10 for s in data)
    # oldest first, the newest last
    assert data[0]["points"][-1]["run_id"] == f"r{n - 1:05d}"
    # old: every metric row of every run (n * 20)
    assert loaded[0] <= CELLS * PER_CELL * 10
