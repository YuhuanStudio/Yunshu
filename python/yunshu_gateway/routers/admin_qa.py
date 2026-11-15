"""Console QA page data: read-only views of the verification result store (``yunshu-verify`` writes it).

- ``GET /v1/yunshu/qa/runs?tier=&commit=&limit=``  recent runs with their verdict and cell counts
- ``GET /v1/yunshu/qa/runs/{run_id}``              one run: counts per status, sessions
- ``GET /v1/yunshu/qa/runs/{run_id}/cells?status=``  its cells (reasons and evidence summary)
- ``GET /v1/yunshu/qa/runs/{run_id}/sessions``     its server sessions (load seconds, loads)
- ``GET /v1/yunshu/qa/coverage``                   per source kind: the latest known status of every manifest item

The store is the sqlite index under ``YUNSHU_VERIFY_RESULTS``, opened query-only per request; nothing here writes it.
With the setting unset every route answers 404 saying so. Results can name models and paths, so they need ``admin``.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from yunshu_engine import settings

from .models import _check_permission

router = APIRouter(tags=["yunshu-admin"])

_COVERAGE_RUNS = 30  # the coverage view looks at this many most recent runs


def _db() -> sqlite3.Connection:
    root = settings.get("YUNSHU_VERIFY_RESULTS")
    if not root:
        raise HTTPException(
            404,
            {
                "code": "qa_not_configured",
                "message": "verification results are not configured: set YUNSHU_VERIFY_RESULTS to the result store directory",
            },
        )
    index = Path(root) / "index.sqlite"
    if not index.is_file():
        raise HTTPException(
            404,
            {
                "code": "qa_no_results",
                "message": f"no verification results yet: {index} does not exist",
            },
        )
    # mode=rw (a read-only open of a WAL database needs its -shm file); query_only makes any write an error.
    db = sqlite3.connect(f"file:{index}?mode=rw", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.row_factory = sqlite3.Row
    return db


def _rows(db: sqlite3.Connection, sql: str, *args: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in db.execute(sql, args).fetchall()]


def _json_cols(row: dict[str, Any], *cols: str) -> dict[str, Any]:
    for c in cols:
        if isinstance(row.get(c), str):
            with contextlib.suppress(ValueError):
                row[c] = json.loads(row[c])
    return row


def _counts(db: sqlite3.Connection, run_id: str) -> dict[str, int]:
    return {
        r["status"]: r["n"]
        for r in db.execute(
            "SELECT status, COUNT(*) AS n FROM cells WHERE run_id=? GROUP BY status",
            (run_id,),
        )
    }


@router.get("/yunshu/qa/runs")
def runs(
    request: Request,
    tier: str | None = Query(None),
    commit: str | None = Query(None, max_length=64),
    limit: int = Query(50, ge=1, le=500),
) -> dict:
    _check_permission(request, "admin")
    sql, args = "SELECT * FROM runs WHERE 1=1", []
    if tier:
        sql += " AND tier=?"
        args.append(tier)
    if commit:
        sql += " AND commit_sha LIKE ?"
        args.append(commit.replace("%", "") + "%")
    with closing(_db()) as db:
        data = _rows(db, sql + " ORDER BY started DESC LIMIT ?", *args, limit)
        for r in data:
            r["cells"] = _counts(db, r["run_id"])
    return {"object": "list", "data": data}


def _run(db: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    found = _rows(db, "SELECT * FROM runs WHERE run_id=?", run_id)
    if not found:
        raise HTTPException(
            404, {"code": "qa_run_not_found", "message": f"no run {run_id!r}"}
        )
    return found[0]


@router.get("/yunshu/qa/runs/{run_id}")
def run_detail(run_id: str, request: Request) -> dict:
    _check_permission(request, "admin")
    with closing(_db()) as db:
        run = _run(db, run_id)
        run["cells"] = _counts(db, run_id)
        run["sessions"] = _rows(
            db, "SELECT * FROM sessions WHERE run_id=? ORDER BY session_id", run_id
        )
    return {"object": "yunshu.qa.run", **run}


@router.get("/yunshu/qa/runs/{run_id}/cells")
def run_cells(
    run_id: str, request: Request, status: str | None = Query(None, max_length=16)
) -> dict:
    _check_permission(request, "admin")
    with closing(_db()) as db:
        _run(db, run_id)
        sql, args = "SELECT * FROM cells WHERE run_id=?", [run_id]
        if status:
            sql += " AND status=?"
            args.append(status)
        data = [
            _json_cols(r, "probes_json", "reasons")
            for r in _rows(db, sql + " ORDER BY cell_id, model", *args)
        ]
    return {"object": "list", "data": data}


@router.get("/yunshu/qa/runs/{run_id}/sessions")
def run_sessions(run_id: str, request: Request) -> dict:
    _check_permission(request, "admin")
    with closing(_db()) as db:
        _run(db, run_id)
        data = _rows(
            db, "SELECT * FROM sessions WHERE run_id=? ORDER BY session_id", run_id
        )
    return {"object": "list", "data": data}


@router.get("/yunshu/qa/coverage")
def coverage(request: Request) -> dict:
    """Latest known status per manifest item over the recent runs; items no recent run executed stay NOT_RUN."""
    _check_permission(request, "admin")
    with closing(_db()) as db:
        recent = [
            r["run_id"]
            for r in db.execute(
                "SELECT run_id FROM runs ORDER BY started DESC LIMIT ?",
                (_COVERAGE_RUNS,),
            )
        ]
        latest: dict[str, str] = {}
        for run_id in reversed(recent):  # oldest first, so a newer result overwrites
            for r in db.execute(
                "SELECT item_id, status FROM coverage WHERE run_id=?", (run_id,)
            ):
                if r["status"] != "NOT_RUN" or r["item_id"] not in latest:
                    latest[r["item_id"]] = r["status"]
    by_kind: dict[str, dict[str, int]] = {}
    for item, st in latest.items():
        row = by_kind.setdefault(item.split(":", 1)[0], {})
        row[st] = row.get(st, 0) + 1
    totals: dict[str, int] = {}
    for row in by_kind.values():
        for st, n in row.items():
            totals[st] = totals.get(st, 0) + n
    return {
        "object": "yunshu.qa.coverage",
        "runs_considered": len(recent),
        "items": len(latest),
        "by_kind": by_kind,
        "totals": totals,
    }


@router.get("/yunshu/qa/trends")
def trends(
    request: Request,
    model: str | None = Query(None, max_length=128),
    kind: str | None = Query(None, max_length=32),
    limit: int = Query(20, ge=2, le=200),
) -> dict:
    """The measured values of every (cell, metric, model) over the most recent runs that produced them, oldest first."""
    _check_permission(request, "admin")
    sql = (
        "SELECT m.cell_id, m.name, m.unit, m.kind, m.value, c.model, r.run_id, r.commit_sha, r.started "
        "FROM metrics m JOIN runs r ON r.run_id=m.run_id "
        "JOIN cells c ON c.run_id=m.run_id AND c.cell_id=m.cell_id WHERE m.value IS NOT NULL"
    )
    args: list[Any] = []
    if model:
        sql += " AND c.model=?"
        args.append(model)
    if kind:
        sql += " AND m.kind=?"
        args.append(kind)
    with closing(_db()) as db:
        rows = _rows(db, sql + " ORDER BY r.started DESC", *args)
    series: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in rows:  # newest first: keep the newest `limit` points of each series, then reverse
        s = series.setdefault(
            (r["cell_id"], r["name"], r["model"] or ""),
            {"cell_id": r["cell_id"], "metric": r["name"], "model": r["model"], "unit": r["unit"], "kind": r["kind"], "points": []},
        )
        if len(s["points"]) < limit:
            s["points"].append({"run_id": r["run_id"], "commit": r["commit_sha"], "value": r["value"], "started": r["started"]})
    data = []
    for s in series.values():
        s["points"].reverse()
        data.append(s)
    data.sort(key=lambda s: (s["cell_id"], s["metric"], s["model"] or ""))
    return {"object": "list", "data": data}
