"""Console QA page data: read-only views of the verification result store (``yunshu-verify`` writes it).

- ``GET /v1/yunshu/qa/runs?tier=&commit=&limit=``  recent runs with their verdict and cell counts
- ``GET /v1/yunshu/qa/runs/{run_id}``              one run: counts per status, sessions
- ``GET /v1/yunshu/qa/runs/{run_id}/cells?status=``  its cells (reasons and evidence summary)
- ``GET /v1/yunshu/qa/runs/{run_id}/sessions``     its server sessions (load seconds, loads)
- ``GET /v1/yunshu/qa/coverage``                   per source kind: the latest known status of every manifest item
- ``GET /v1/yunshu/qa/coverage/trend?runs=``      per recent run (oldest first): item counts by status
- ``GET /v1/yunshu/qa/ab/{run_id}``               an A/B run (tier ``ab``): base and candidate, the comparison per stage, the arm cells
- ``GET /v1/yunshu/qa/trend?cell=&metric=&model=&ctx=``  one metric's values over the recent runs (commit, time, value, noise)

The store is the sqlite index under ``YUNSHU_VERIFY_RESULTS``, opened query-only per request; nothing here writes it.
The A/B base commit and label are not columns of the index (the run event carries them), so the A/B route reads that one
run's ``runs/<run_id>/events.jsonl`` read-only; only run ids the index already knows are ever opened.
With the setting unset every route answers 404 saying so. Results can name models and paths, so they need ``admin``.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from yunshu_engine import settings

from ..auth_guard import check_permission as _check_permission

router = APIRouter(tags=["yunshu-admin"])

_COVERAGE_RUNS = 30  # the coverage view looks at this many most recent runs


def _root() -> Path:
    root = settings.get("YUNSHU_VERIFY_RESULTS")
    if not root:
        raise HTTPException(
            404,
            {
                "code": "qa_not_configured",
                "message": "verification results are not configured: set YUNSHU_VERIFY_RESULTS to the result store directory",
            },
        )
    return Path(root)


def _db() -> sqlite3.Connection:
    index = _root() / "index.sqlite"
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
    inner = (
        "SELECT m.cell_id, m.name, m.unit, m.kind, m.value, c.model, r.run_id, r.commit_sha, r.started, "
        "ROW_NUMBER() OVER (PARTITION BY m.cell_id, m.name, COALESCE(c.model, '') ORDER BY r.started DESC) AS rn "
        "FROM metrics m JOIN runs r ON r.run_id=m.run_id "
        "JOIN cells c ON c.run_id=m.run_id AND c.cell_id=m.cell_id WHERE m.value IS NOT NULL"
    )
    args: list[Any] = []
    if model:
        inner += " AND c.model=?"
        args.append(model)
    if kind:
        inner += " AND m.kind=?"
        args.append(kind)
    # the newest `limit` points of each series are cut in SQL: the whole history of every metric is never loaded
    sql = f"SELECT * FROM ({inner}) WHERE rn <= ?"
    args.append(limit)
    with closing(_db()) as db:
        rows = _rows(db, sql + " ORDER BY started DESC", *args)
    series: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in (
        rows
    ):  # newest first: keep the newest `limit` points of each series, then reverse
        s = series.setdefault(
            (r["cell_id"], r["name"], r["model"] or ""),
            {
                "cell_id": r["cell_id"],
                "metric": r["name"],
                "model": r["model"],
                "unit": r["unit"],
                "kind": r["kind"],
                "points": [],
            },
        )
        if len(s["points"]) < limit:
            s["points"].append(
                {
                    "run_id": r["run_id"],
                    "commit": r["commit_sha"],
                    "value": r["value"],
                    "started": r["started"],
                }
            )
    data = []
    for s in series.values():
        s["points"].reverse()
        data.append(s)
    data.sort(key=lambda s: (s["cell_id"], s["metric"], s["model"] or ""))
    return {"object": "list", "data": data}


_ARM_VARIANT = re.compile(
    r"^(?P<arm>.+)\.r(?P<round>\d+)$"
)  # arm cells are variants "<arm>.r<round>"
_AB_STAGE_VARIANT = "base-vs-cand"  # the variant of the comparison cells "ab:<stage>"


def _run_event_extras(run_id: str) -> dict[str, Any]:
    """The fields of the run's last ``run`` event that the index does not keep (base commit, label, suite)."""
    path = _root() / "runs" / run_id / "events.jsonl"
    found: dict[str, Any] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return found
    for line in lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("t") == "run":
            found = {k: ev[k] for k in ("base_sha", "label", "suite") if k in ev}
    return found


@router.get("/yunshu/qa/ab/{run_id}")
def ab_run(run_id: str, request: Request) -> dict:
    """An A/B run: base and candidate commits, the comparison of every stage, and the per-arm cells by round."""
    _check_permission(request, "admin")
    with closing(_db()) as db:
        run = _run(db, run_id)
        if run["tier"] != "ab":
            raise HTTPException(
                404,
                {
                    "code": "qa_not_ab_run",
                    "message": f"run {run_id!r} is tier {run['tier']!r}, not an A/B run",
                },
            )
        cells = _rows(
            db,
            "SELECT * FROM cells WHERE run_id=? ORDER BY cell_id, model, variant",
            run_id,
        )
        metrics = _rows(
            db,
            "SELECT cell_id, name, value, unit, n, noise, ctx, kind FROM metrics WHERE run_id=? AND cell_id LIKE 'ab:%' ORDER BY name, ctx",
            run_id,
        )
    extras = _run_event_extras(run_id)
    per_stage: dict[str, dict[str, dict[str, Any]]] = {}
    for m in metrics:
        if m["kind"] == "budget":
            continue
        base, _, suffix = str(m["name"]).rpartition(".")
        if suffix not in ("delta_pct", "noise_pct"):
            continue
        stage = m["cell_id"][len("ab:") :]
        row = per_stage.setdefault(stage, {}).setdefault(
            f"{base}@{m['ctx']}" if m["ctx"] is not None else base,
            {"metric": base, "ctx": m["ctx"], "unit": m["unit"], "n": m["n"]},
        )
        row[suffix] = m["value"]
    budget = {m["name"]: m["value"] for m in metrics if m["cell_id"] == "ab:budget"}
    comparison, arms = [], []
    for c in cells:
        if c["variant"] == _AB_STAGE_VARIANT and c["cell_id"].startswith("ab:"):
            stage = c["cell_id"][len("ab:") :]
            comparison.append(
                {
                    "stage": stage,
                    "cell_id": c["cell_id"],
                    "status": c["status"],
                    "reasons": _json_cols(dict(c), "reasons")["reasons"] or [],
                    "rows": list(per_stage.get(stage, {}).values()),
                }
            )
            continue
        arm = _ARM_VARIANT.match(c["variant"] or "")
        arms.append(
            {
                "cell_id": c["cell_id"],
                "arm": arm["arm"] if arm else c["variant"],
                "round": int(arm["round"]) if arm else None,
                "status": c["status"],
                "wall_s": c["wall_s"],
                "reasons": _json_cols(dict(c), "reasons")["reasons"] or [],
            }
        )
    return {
        "object": "yunshu.qa.ab",
        "run_id": run_id,
        "verdict": run["verdict"],
        "device": run["device"],
        "started": run["started"],
        "candidate": {"commit": run["commit_sha"], "branch": run["branch"]},
        "base": {"commit": extras.get("base_sha")},
        "label": extras.get("label"),
        "suite": extras.get("suite"),
        "gpu_s": run["gpu_s"],
        "loads": budget.get("loads"),
        "comparison": comparison,
        "arms": arms,
    }


@router.get("/yunshu/qa/trend")
def trend(
    request: Request,
    cell: str = Query(..., min_length=1, max_length=200),
    metric: str = Query(..., min_length=1, max_length=200),
    model: str | None = Query(None, max_length=128),
    ctx: int | None = Query(None),
    limit: int = Query(50, ge=2, le=500),
) -> dict:
    """One metric's values over the most recent ``limit`` runs, oldest first. A point is one (run, context length): a run
    that recorded the metric more than once gives the mean of its values, with ``samples`` saying how many there were.
    ``contexts`` lists the context lengths in the answer, so a caller can plot one of them."""
    _check_permission(request, "admin")
    sql = (
        "SELECT m.value, m.noise, m.unit, m.ctx, r.run_id, r.commit_sha, r.started FROM metrics m "
        "JOIN runs r ON r.run_id=m.run_id WHERE m.cell_id=? AND m.name=? AND m.value IS NOT NULL"
    )
    args: list[Any] = [cell, metric]
    if model:
        sql += " AND EXISTS (SELECT 1 FROM cells c WHERE c.run_id=m.run_id AND c.cell_id=m.cell_id AND c.model=?)"
        args.append(model)
    if ctx is not None:
        sql += " AND m.ctx=?"
        args.append(ctx)
    with closing(_db()) as db:
        rows = _rows(db, sql + " ORDER BY r.started DESC", *args)
    recent: list[str] = []  # the run ids, newest first, up to `limit`
    groups: dict[tuple[str, int | None], dict[str, Any]] = {}
    for r in rows:
        if r["run_id"] not in recent:
            if len(recent) >= limit:
                continue
            recent.append(r["run_id"])
        g = groups.setdefault(
            (r["run_id"], r["ctx"]),
            {
                "run_id": r["run_id"],
                "commit": r["commit_sha"],
                "time": r["started"],
                "ctx": r["ctx"],
                "noise": r["noise"],
                "values": [],
            },
        )
        g["values"].append(r["value"])
    points = []
    for g in groups.values():
        vals = g.pop("values")
        points.append({**g, "value": sum(vals) / len(vals), "samples": len(vals)})
    points.sort(
        key=lambda p: (
            p["time"] is None,
            p["time"] or 0,
            p["ctx"] if p["ctx"] is not None else -1,
        )
    )
    return {
        "object": "yunshu.qa.trend",
        "cell": cell,
        "metric": metric,
        "model": model,
        "unit": rows[0]["unit"] if rows else None,
        "contexts": sorted({p["ctx"] for p in points if p["ctx"] is not None}),
        "points": points,
    }


@router.get("/yunshu/qa/coverage/trend")
def coverage_trend(request: Request, runs: int = Query(20, ge=2, le=200)) -> dict:
    """Item counts by status for each of the most recent runs, oldest first (a run with no coverage rows has empty counts)."""
    _check_permission(request, "admin")
    with closing(_db()) as db:
        recent = _rows(
            db,
            "SELECT run_id, commit_sha, started, tier FROM runs ORDER BY started DESC LIMIT ?",
            runs,
        )
        data = []
        for r in reversed(recent):
            counts = {
                row["status"]: row["n"]
                for row in db.execute(
                    "SELECT status, COUNT(*) AS n FROM coverage WHERE run_id=? GROUP BY status",
                    (r["run_id"],),
                )
            }
            data.append(
                {
                    "run_id": r["run_id"],
                    "commit": r["commit_sha"],
                    "started": r["started"],
                    "tier": r["tier"],
                    "counts": counts,
                    "items": sum(counts.values()),
                }
            )
    return {"object": "list", "data": data}
