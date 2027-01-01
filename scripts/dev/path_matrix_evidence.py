#!/usr/bin/env python3
"""Backfill the real-run evidence of every ``engaged`` path_matrix cell (VERIFY2 F24).

``ev`` (code needles) proves the wiring exists; ``run`` proves a real run engaged it. A cell's ``run`` list is built from, in order:
1. the newest PASS of every verification cell whose ``covers`` names ``feature:<feature>@<column>`` (results store
   ``index.sqlite``: run id, cell, model, status);
2. gpuq job labels cited in the cell's ``why`` text that exist in the gpuq job directory (``{"job": id}``).
Cells with neither stay without ``run``: tests/unit/test_path_parity.py lists them in UNPROVEN_ENGAGED (shrink-only) and refuses a
new engaged cell without evidence.

    python scripts/dev/path_matrix_evidence.py [--write] [--store DIR] [--gpuq DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
MATRIX = ROOT / "python" / "yunshu_engine" / "path_matrix.json"
JOB_TOKEN = re.compile(
    r"\b((?:modv2|modm|verify2|ab|omni|pm|p5|ctx1m|t1|gap)[a-z0-9]*-[a-z0-9][a-z0-9.\-]*|1[0-2]\d\d-\d{6}-\d\d-[a-z0-9.\-]+)"
)


def covering_cells() -> dict[tuple[str, str], list[str]]:
    from yunshu_verify.spec import load_cells

    out: dict[tuple[str, str], list[str]] = {}
    for c in load_cells():
        for item in c.covers:
            m = re.fullmatch(r"feature:([a-z0-9_]+)@([a-z0-9_]+)", item)
            if m:
                out.setdefault((m[1], m[2]), []).append(c.id)
    return out


PACKED_FAMILIES = (
    "qwen3_5",
    "qwen4_exp",
)  # the packed layers (column batch); every other family runs the generic / dense layer (column generic)


def column_models(column: str) -> set[str]:
    """Catalog models that serve a path column: a PASS on a packed 27B says nothing about the generic layer."""
    from yunshu_verify.sources.models import load_catalog

    cat = load_catalog()
    entries = cat.values() if isinstance(cat, dict) else cat
    out = set()
    for e in entries:
        packed = e.get("family") in PACKED_FAMILIES
        if (column == "batch") == packed:
            out.add(e["id"])
    return out


def store_runs(
    db: Path, cell_ids: list[str], models: set[str] | None = None
) -> list[dict]:
    if not cell_ids or not db.exists():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    q = ",".join("?" * len(cell_ids))
    rows = con.execute(
        f"select c.run_id, c.cell_id, c.model, r.started from cells c join runs r on r.run_id = c.run_id "
        f"where c.status = 'PASS' and c.cell_id in ({q}) order by r.started desc",
        cell_ids,
    ).fetchall()
    con.close()
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for run_id, cell, model, _ in rows:
        if models is not None and model not in models:
            continue
        if (cell, model) in seen:
            continue
        seen.add((cell, model))
        out.append({"run": run_id, "cell": cell, "model": model, "status": "PASS"})
        if len(out) >= 2:
            break
    return out


def job_ids(gpuq: Path) -> dict[str, str]:
    """label (and id) -> job id for every job that finished done with rc 0 (a cited job that failed proves nothing)."""
    out: dict[str, str] = {}
    for f in [
        *(gpuq / "jobs").glob("*.json"),
        *(gpuq / "jobs" / "archive").glob("*.json"),
    ]:
        try:
            j = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if j.get("state") != "done" or j.get("rc") != 0:
            continue
        out[j["id"]] = j["id"]
        if j.get("label"):
            out.setdefault(j["label"], j["id"])
    return out


def cited_jobs(why: str, jobs: dict[str, str]) -> list[dict]:
    found: list[dict] = []
    for tok in JOB_TOKEN.findall(why or ""):
        tok = tok.rstrip(".-")
        if tok in jobs and not any(j["job"] == jobs[tok] for j in found):
            found.append({"job": jobs[tok]})
    return found[:3]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--store", default=str(host.RESULTS))
    ap.add_argument("--gpuq", default=host.GPUQ_DIR_DEFAULT)
    a = ap.parse_args(argv)
    d = json.loads(MATRIX.read_text())
    cover = covering_cells()
    jobs = job_ids(Path(a.gpuq))
    proven = unproven = 0
    missing: list[str] = []
    for fid, feat in d["features"].items():
        for col, cell in feat["cells"].items():
            if cell["s"] != "engaged":
                continue
            run = store_runs(
                Path(a.store) / "index.sqlite",
                cover.get((fid, col), []),
                column_models(col),
            ) + cited_jobs(cell.get("why", ""), jobs)
            if run:
                cell["run"] = run
                proven += 1
            else:
                cell.pop("run", None)
                unproven += 1
                missing.append(f"{fid}@{col}")
    print(f"engaged cells with real-run evidence: {proven}; without: {unproven}")
    print("UNPROVEN:", " ".join(missing))
    if a.write:
        MATRIX.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
