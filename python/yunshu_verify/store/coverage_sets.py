"""Coverage of a run without one row per manifest item.

Every run covers the whole manifest (about 2,500 items), and almost every item is NOT_RUN or EXCLUDED. A run therefore stores
a *coverage set* (item, default status, cells; identical for every run of the same manifest, kept once under its content hash in
``coverage_sets/<id>.json`` and in the index) plus the coverage rows of the items whose status differs from their default.
The effective status of an item in a run is its row when it has one, else its default in the run's set."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from yunshu_common.coverage_view import run_counts, run_statuses  # noqa: F401  (the readers live where the gateway can import them)

from .schema import DEFAULT_STATUSES


def set_id(items: list[list]) -> str:
    """Content hash of ``[[item_id, default_status, cell_ids], ...]`` (sorted by item)."""
    body = json.dumps(
        sorted(items, key=lambda r: r[0]), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(body.encode()).hexdigest()[:20]


def set_file(root: Path, sid: str) -> Path:
    return root / "coverage_sets" / f"{sid}.json"


def write_set(root: Path, items: list[list]) -> str:
    sid = set_id(items)
    f = set_file(root, sid)
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(
            json.dumps(sorted(items, key=lambda r: r[0]), separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp, f)
    return sid


def _cells_text(cells) -> str | None:
    return (
        cells
        if cells is None or isinstance(cells, str)
        else json.dumps(cells, sort_keys=True)
    )


def load_set(db, root: Path, sid: str) -> None:
    """Put a set from its file into the index (once)."""
    if db.execute(
        "SELECT 1 FROM coverage_set_items WHERE set_id=? LIMIT 1", (sid,)
    ).fetchone():
        return
    items = json.loads(set_file(root, sid).read_text(encoding="utf-8"))
    db.executemany(
        "INSERT OR REPLACE INTO coverage_set_items VALUES (?,?,?,?)",
        [(sid, i, st, _cells_text(c)) for i, st, c in items],
    )


def compress_legacy(db) -> int:
    """Fold the per-item rows of runs stored before coverage sets into a set plus the non-default rows. An item with a measured
    status was mapped (never excluded), so its default is NOT_RUN. Returns the number of default rows removed."""
    runs = [
        r[0]
        for r in db.execute(
            "SELECT DISTINCT run_id FROM coverage WHERE run_id NOT IN (SELECT run_id FROM coverage_runs)"
        )
    ]
    removed = 0
    for rid in runs:
        rows = db.execute(
            "SELECT item_id, status, cell_ids FROM coverage WHERE run_id=?", (rid,)
        ).fetchall()
        items = [
            [i, st if st in DEFAULT_STATUSES else "NOT_RUN", json.loads(c) if c else []]
            for i, st, c in rows
        ]
        sid = set_id(items)
        if not db.execute(
            "SELECT 1 FROM coverage_set_items WHERE set_id=? LIMIT 1", (sid,)
        ).fetchone():
            db.executemany(
                "INSERT INTO coverage_set_items VALUES (?,?,?,?)",
                [(sid, i, st, json.dumps(c, sort_keys=True)) for i, st, c in items],
            )
        db.execute("INSERT OR REPLACE INTO coverage_runs VALUES (?,?)", (rid, sid))
        removed += db.execute(
            f"DELETE FROM coverage WHERE run_id=? AND status IN ({','.join('?' * len(DEFAULT_STATUSES))})",
            (rid, *DEFAULT_STATUSES),
        ).rowcount
    return removed
