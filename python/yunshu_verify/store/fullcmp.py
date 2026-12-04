"""Cross-engine comparison runs (the fullcmp harness) in the results store.

The harness writes one raw file per engine, cell and rep (``<engine>/<cell>-r<rep>.jsonl``): a ``session`` record (engine, version, release date,
binary hash, job id, device, contention, quiet-machine gate, swap, engaged spec mode, harness commit) and measurement parts (decode, conc, memory)
that end in ``part_done``. A file without a complete ``part_done`` is not ingested (counted as incomplete). Every sample becomes a
``fullcmp_samples`` row carrying its session's environment evidence, and the job's gpuq record goes to ``job_stats`` like any other run."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import cast

from .runs import _j, ingest_jobs

GB = 2**30
PHASE_ALIAS = {"fu": "turn2"}


def create(db) -> None:
    db.execute(
        "CREATE TABLE IF NOT EXISTS fullcmp_samples (run_id TEXT, engine TEXT, version TEXT, release_date TEXT, binary_sha TEXT, model TEXT, "
        "weights TEXT, cell TEXT, ctx INTEGER, conc INTEGER, kind TEXT, metric TEXT, unit TEXT, rep INTEGER, trial INTEGER, value REAL, job_id TEXT, "
        "job_start REAL, job_end REAL, device TEXT, contended INTEGER, gpu_exclusive INTEGER, quiet_ok INTEGER, swap_growth_gb REAL, spec_engaged TEXT, "
        "spec_expected TEXT, harness_commit TEXT, harness_dirty INTEGER, "
        "PRIMARY KEY (run_id, engine, cell, metric, rep, trial))"
    )


def _samples(part: dict) -> list[tuple[str, str, int | None, float]]:
    """(metric, unit, trial, value) of one measurement part."""
    kind = part.get("part")
    if kind == "decode":
        ph = PHASE_ALIAS.get(cast(str, part.get("phase")), part.get("phase"))
        out: list[tuple[str, str, int | None, float]] = []
        if part.get("dec_tps") is not None:
            out.append((f"{ph}_dec_tps", "tok/s", None, float(part["dec_tps"])))
        if part.get("ttft_s") is not None:
            out.append((f"{ph}_ttft_s", "s", None, float(part["ttft_s"])))
        return out
    if kind == "conc":
        out = []
        for m, k in (
            ("conc_agg_tps", "agg_tps"),
            ("conc_dec_median_tps", "dec_median"),
        ):
            if part.get(k) is not None:
                out.append((m, "tok/s", part.get("trial"), float(part[k])))
        return out
    if kind == "memory" and part.get("peak_footprint_gib") is not None:
        return [("peak_footprint_gib", "GiB", None, float(part["peak_footprint_gib"]))]
    return []


def ingest_file(db, path: Path) -> int | str | None:
    """One raw cell file; the number of samples written, "wiring_only" for a wiring check (rejected), or None when the file is incomplete (no ``part_done`` with ``complete``)."""
    rows = [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    sess = next((r for r in rows if r.get("part") == "session"), None)
    if sess and sess.get("wiring_only"):
        return "wiring_only"  # a wiring check (quiet gates bypassed) is no timing evidence: never stored, so never public
    if sess and sess.get("direction_only"):
        return "direction_only"  # a direction run (quiet gate recorded, not enforced) ranks engines: never stored, so never public
    if not sess or not any(
        r.get("part") == "part_done" and r.get("complete") for r in rows
    ):
        return None
    sw0, sw1 = (
        (sess.get("swap_start") or {}).get("used_bytes"),
        (sess.get("swap_end") or {}).get("used_bytes"),
    )
    quiet = [
        (sess.get(k) or {}).get("ok")
        for k in ("quiet_pre", "quiet_post")
        if sess.get(k) is not None
    ]
    n = 0
    for part in rows:
        for metric, unit, trial, value in _samples(part):
            conc = int(part.get("n") or 1)
            db.execute(
                "INSERT OR REPLACE INTO fullcmp_samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (sess.get("run_id"), sess["engine"], sess.get("version"), sess.get("release_date"), sess.get("binary_sha256"), sess.get("model"),
                 sess.get("weights_vs_oQ4e"), sess.get("cell"), part.get("ctx"), conc, part.get("kind"), metric, unit, sess.get("rep", 0), trial or 0,
                 value, sess.get("job_id"), sess.get("job_start_s"), sess.get("job_end_s"), sess.get("device"), int(bool(sess.get("contended"))),
                 int(bool(sess.get("gpu_exclusive"))), None if not quiet else int(all(quiet)),
                 None if sw0 is None or sw1 is None else round((sw1 - sw0) / GB, 3), sess.get("engaged_spec_mode"), sess.get("spec_mode_expected"),
                 sess.get("harness_commit"), int(bool(sess.get("harness_dirty")))),
            )  # fmt: skip
            n += 1
    return n


def ingest_root(db, raw_root: Path, gpuq_dir: Path | None = None) -> dict[str, int]:
    """Every complete cell file under a fullcmp raw root, and the gpuq record of each job they ran in."""
    create(db)
    counts = {"files": 0, "samples": 0, "incomplete": 0, "jobs": 0}
    jobs: dict[str, str] = {}
    for f in sorted(raw_root.glob("*/*.jsonl")):
        if f.name.endswith((".telemetry.jsonl",)) or ".superseded" in f.name:
            continue
        got = ingest_file(db, f)
        if got in ("wiring_only", "direction_only"):
            counts[got] = counts.get(got, 0) + 1
            continue
        if got is None:
            counts["incomplete"] += 1
            continue
        counts["files"] += 1
        counts["samples"] += cast(int, got)
    for rid, jid in db.execute(
        "SELECT DISTINCT run_id, job_id FROM fullcmp_samples WHERE job_id IS NOT NULL"
    ).fetchall():
        jobs[jid] = rid
    for jid, rid in jobs.items():
        counts["jobs"] += ingest_jobs(db, rid, [jid], gpuq_dir)
    db.commit()
    return counts


def stats(values: list[float]) -> dict:
    med = statistics.median(values)
    return {
        "median": med,
        "mad": statistics.median([abs(v - med) for v in values]),
        "n": len(values),
    }


__all__ = ["create", "ingest_file", "ingest_root", "stats", "_j"]
