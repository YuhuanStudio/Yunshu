"""Normalized run records: one row per A/B run, per stage, per measured metric (with its interval), per refactor-equivalence run, and the
environment each ran in. Everything is derived from what the tools already write (``ab/*/verdict.json``, ``refequiv/*.json``), so the same
functions serve a live run (called as it lands) and the backfill of every earlier one. The tables live in the store's ``index.sqlite``."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .. import paths

PINNED = ("mlx", "mlx-lm", "mlx-vlm", "mlx-metal", "mlx-audio")


def _run(*cmd: str, cwd: Path | None = None) -> str:
    try:
        return subprocess.run(
            list(cmd), capture_output=True, text=True, timeout=20, cwd=cwd
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def pins_at(repo: Path, commit: str) -> dict[str, str]:
    """The versions of the MLX packages the lock file of ``commit`` pins (what an arm built from that commit runs on)."""
    text = _run("git", "-C", str(repo), "show", f"{commit}:uv.lock")
    out: dict[str, str] = {}
    for name in PINNED:
        m = re.search(
            rf'\[\[package\]\]\nname = "{re.escape(name)}"\nversion = "([^"]+)"', text
        )
        if m:
            out[name.replace("-", "_")] = m.group(1)
    return out


def fingerprint(repo: Path | None = None, commit: str | None = None) -> dict[str, Any]:
    """The environment of this host right now: OS, chip, memory, power and thermal state, load, swap, and the pinned MLX versions."""
    fp: dict[str, Any] = {
        "macos": _run("sw_vers", "-productVersion").strip(),
        "chip": _run("sysctl", "-n", "machdep.cpu.brand_string").strip(),
        "mem_gb": round(
            int(_run("sysctl", "-n", "hw.memsize").strip() or 0) / 2**30, 1
        ),
        "load1": round(os.getloadavg()[0], 2),
        "swap": _run("sysctl", "-n", "vm.swapusage").strip(),
        "power": "AC" if "AC Power" in _run("pmset", "-g", "batt") else "battery",
        "thermal": next(
            (
                ln.strip()
                for ln in _run("pmset", "-g", "therm").splitlines()
                if "CPU_Speed_Limit" in ln
            ),
            "nominal",
        ),
        "captured": time.time(),
    }
    if repo and commit:
        fp.update(pins_at(repo, commit))
    return fp


REFEQUIV_HOST_COLUMNS = (
    ("host_base_us", "REAL"),
    ("host_cand_us", "REAL"),
    ("host_threshold_us", "REAL"),
    ("host_verdict", "TEXT"),
    ("host_reps", "INTEGER"),
)


def create(db) -> None:
    db.executescript(
        """
CREATE TABLE IF NOT EXISTS env (run_id TEXT PRIMARY KEY, source TEXT, fingerprint TEXT);
CREATE TABLE IF NOT EXISTS ab_runs (run_id TEXT PRIMARY KEY, label TEXT, model TEXT, suite TEXT, base TEXT, cand TEXT,
  base_dirty INTEGER, cand_dirty INTEGER, base_env TEXT, cand_env TEXT, shared_env TEXT, overall TEXT, exit_code INTEGER,
  started REAL, ended REAL, gpu_minutes REAL, loads INTEGER, rounds INTEGER, jobs TEXT, infra_error TEXT);
CREATE TABLE IF NOT EXISTS ab_stages (run_id TEXT, stage TEXT, status TEXT, wall_s REAL, gpu_s REAL, reasons TEXT, numbers TEXT,
  PRIMARY KEY (run_id, stage));
CREATE TABLE IF NOT EXISTS ab_metrics (run_id TEXT, stage TEXT, metric TEXT, protocol TEXT, unit TEXT, base_median REAL, cand_median REAL,
  delta_pct REAL, ci_lo REAL, ci_hi REAL, mde_pct REAL, noise_pct REAL, n INTEGER, tol_pct REAL, verdict TEXT, resident INTEGER,
  stopped TEXT, residencies INTEGER, detail TEXT, PRIMARY KEY (run_id, stage, metric));
CREATE TABLE IF NOT EXISTS refequivs (run_id TEXT PRIMARY KEY, base TEXT, cand TEXT, model TEXT, mode TEXT, status TEXT,
  decode_equal INTEGER, prefill_equal INTEGER, calls_changed INTEGER, host_diff_us REAL, host_lo REAL, host_hi REAL, serial INTEGER,
  peak_gb TEXT, wall_s REAL, source TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS job_stats (run_id TEXT, job_id TEXT, priority INTEGER, state TEXT, rc INTEGER, wall_s REAL, peak_gb REAL, mem_gb REAL,
  contended INTEGER, paused INTEGER, host_swap_mb REAL, job_swap_mb REAL, available_min_mb REAL, foreign_cpu_mean_pct REAL, PRIMARY KEY (run_id, job_id));
CREATE TABLE IF NOT EXISTS kernel_timing (run_id TEXT, source TEXT, tree TEXT, what TEXT, kernel TEXT, ops INTEGER, gpu_us REAL,
  PRIMARY KEY (run_id, source, tree, what, kernel));
CREATE INDEX IF NOT EXISTS ab_metrics_by ON ab_metrics (metric, run_id);
CREATE INDEX IF NOT EXISTS ab_runs_by ON ab_runs (model, started);
"""
    )
    # MS-147: the host-time column of a refequiv (base / cand median us per round, the threshold the CI is judged by, its verdict and
    # the paired reps); a store created before has the table without them
    have = {r[1] for r in db.execute("PRAGMA table_info(refequivs)")}
    for col, typ in REFEQUIV_HOST_COLUMNS:
        if col not in have:
            db.execute(f"ALTER TABLE refequivs ADD COLUMN {col} {typ}")


def _j(v: Any) -> str | None:
    return None if v is None else json.dumps(v, sort_keys=True, default=str)


def _metric_rows(stage: str, numbers: dict) -> list[dict]:
    out = []
    for r in (
        numbers.get("pairs") or []
    ):  # the paired residency protocol: interval, minimum detectable effect, pair count
        ci = r.get("ci_pct") or [None, None]
        out.append(dict(metric=r.get("metric"), protocol="paired", unit=r.get("unit"), base_median=r.get("base_median"),
                        cand_median=r.get("cand_median"), delta_pct=r.get("delta_pct"), ci_lo=ci[0], ci_hi=ci[1],
                        mde_pct=r.get("mde_pct"), noise_pct=None, n=r.get("n_pairs"), tol_pct=r.get("tol_pct"),
                        verdict=r.get("verdict"), resident=int(bool(numbers.get("resident"))), stopped=r.get("stopped"),
                        residencies=len(r.get("residency_pairs") or ()) or None, detail=r))  # fmt: skip
    for r in (
        numbers.get("cells") or []
    ):  # the rounds protocol: per-round deltas, noise as the half range
        out.append(dict(metric=r.get("metric"), protocol="rounds", unit=None, base_median=r.get("base_median"),
                        cand_median=r.get("cand_median"), delta_pct=r.get("delta_pct"), ci_lo=None, ci_hi=None, mde_pct=None,
                        noise_pct=r.get("noise_pct"), n=r.get("n"), tol_pct=numbers.get("tol_pct"), verdict=r.get("verdict"),
                        resident=None, stopped=None, residencies=None, detail=r))  # fmt: skip
    for r in out:
        r["stage"] = stage
    return [r for r in out if r["metric"]]


def ingest_ab(db, v: dict, *, env: dict | None = None, env_source: str = "live") -> int:
    """One A/B verdict dict (``verdict.json``) -> ab_runs, ab_stages, ab_metrics, env. Returns the metric rows written."""
    create(db)
    rid = v["run_id"]
    base, cand = v.get("base") or {}, v.get("cand") or {}
    db.execute(
        "INSERT OR REPLACE INTO ab_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (rid, v.get("label"), v.get("model"), v.get("suite"), base.get("commit"), cand.get("commit"), int(bool(base.get("dirty"))),
         int(bool(cand.get("dirty"))), _j(v.get("base_env")), _j(v.get("cand_env")), _j(v.get("env")), v.get("overall"),
         v.get("exit_code"), v.get("started"), v.get("ended"), v.get("gpu_minutes"), v.get("loads"), v.get("rounds"),
         _j(v.get("jobs")), v.get("infra_error") or None),
    )  # fmt: skip
    n = 0
    for s in v.get("stages") or []:
        db.execute("INSERT OR REPLACE INTO ab_stages VALUES (?,?,?,?,?,?,?)",
                   (rid, s["name"], s["status"], s.get("wall_s"), s.get("gpu_s"), _j(s.get("reasons")), _j(s.get("numbers"))))  # fmt: skip
        for r in _metric_rows(s["name"], s.get("numbers") or {}):
            db.execute("INSERT OR REPLACE INTO ab_metrics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (rid, r["stage"], r["metric"], r["protocol"], r["unit"], r["base_median"], r["cand_median"], r["delta_pct"],
                        r["ci_lo"], r["ci_hi"], r["mde_pct"], r["noise_pct"], r["n"], r["tol_pct"], r["verdict"], r["resident"],
                        r["stopped"], r["residencies"], _j(r["detail"])))  # fmt: skip
            n += 1
    if env is not None:
        db.execute(
            "INSERT OR REPLACE INTO env VALUES (?,?,?)", (rid, env_source, _j(env))
        )
    return n


GPUQ_DIR_DEFAULT = paths.GPUQ_DIR_DEFAULT


def ingest_jobs(
    db, run_id: str, job_ids: list[str], gpuq_dir: Path | None = None
) -> int:
    """The gpuq record of each job of a run: peak memory, reservation, wall time, contention, pauses, swap, foreign CPU. A job whose record is gone
    (gpuq prunes old ones) is skipped, never invented."""
    create(db)
    d = Path(gpuq_dir or os.environ.get("GPUQ_DIR") or GPUQ_DIR_DEFAULT) / "jobs"
    n = 0
    for jid in job_ids:
        f = d / f"{jid}.json"
        try:
            j = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        wall = (
            (j["ended"] - j["started"]) if j.get("ended") and j.get("started") else None
        )
        db.execute(
            "INSERT OR REPLACE INTO job_stats VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, jid, j.get("priority"), j.get("state"), j.get("rc"), wall, j.get("peak_gb"), j.get("mem_gb"), int(bool(j.get("contended"))),
             int(bool(j.get("paused"))), j.get("host_swap_mb"), j.get("job_swap_mb"), j.get("available_min_mb"), j.get("foreign_cpu_mean_pct")),
        )  # fmt: skip
        n += 1
    return n


def ingest_perop(db, run_id: str, result: dict, source: str = "perop") -> int:
    """Per-kernel GPU time from a ``refequiv.perop`` result (``profiles`` of ``{decode, prefill: {by_kernel}}`` per tree)."""
    create(db)
    n = 0
    for tree, prof in zip(
        result.get("trees") or [], result.get("profiles") or [], strict=False
    ):
        for what in ("decode", "prefill"):
            for kernel, v in ((prof.get(what) or {}).get("by_kernel") or {}).items():
                db.execute("INSERT OR REPLACE INTO kernel_timing VALUES (?,?,?,?,?,?,?)",
                           (run_id, source, str(tree), what, kernel, v.get("ops"), v.get("gpu_us")))  # fmt: skip
                n += 1
    return n


def ingest_refequiv(db, run_id: str, r: dict, *, source: str = "live") -> None:
    create(db)
    d = r.get("dispatch_trace") or {}
    host = r.get("host_us_per_round") or {}
    diff = host.get("diff") or {}
    cc = r.get("call_counts") or {}
    db.execute(
        "INSERT OR REPLACE INTO refequivs (run_id, base, cand, model, mode, status, decode_equal, prefill_equal, calls_changed, host_diff_us, "
        "host_lo, host_hi, serial, peak_gb, wall_s, source, detail, host_base_us, host_cand_us, host_threshold_us, host_verdict, host_reps) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, r.get("base_tree"), r.get("cand_tree"), r.get("model"), r.get("mode"), r.get("status"),
         int(bool((d.get("decode") or {}).get("equal"))), int(bool((d.get("prefill") or {}).get("equal"))), cc.get("n_changed"),
         diff.get("median"), diff.get("lo"), diff.get("hi"), int(bool(r.get("serial"))), _j(r.get("peak_gb")), r.get("wall_s"), source,
         _j({"settings": r.get("settings"), "ctx": r.get("ctx")}),
         host.get("base_median"), host.get("cand_median"), host.get("threshold_us"), host.get("verdict"), host.get("reps")),
    )  # fmt: skip


def ingest_retro(db, jsonl: Path) -> int:
    """The early-month comparison records (``results.jsonl`` of the fullcmp archive: one record per engine, cell and metric) as ``retro_records``;
    ``strict`` / ``ref`` are the audit's validity views, kept so a number is never read without its verdict."""
    db.execute(
        "CREATE TABLE IF NOT EXISTS retro_records (id TEXT PRIMARY KEY, batch TEXT, engine TEXT, cell TEXT, context_tokens INTEGER, conc INTEGER, "
        "kind TEXT, metric TEXT, unit TEXT, value REAL, reps INTEGER, noise_pct REAL, date TEXT, strict INTEGER, ref INTEGER, failures TEXT)"
    )
    n = 0
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        v = r.get("validity") or {}
        db.execute(
            "INSERT OR REPLACE INTO retro_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r["id"], r.get("batch"), r.get("engine"), r.get("cell"), r.get("context_tokens"), r.get("conc"), r.get("kind"), r.get("metric"),
             r.get("unit"), r.get("value"), r.get("reps"), r.get("noise_pct"), r.get("date"), int(bool(v.get("strict"))), int(bool(v.get("ref"))),
             _j((v.get("strict_failures") or []) + (v.get("ref_failures") or []))),
        )  # fmt: skip
        n += 1
    db.commit()
    return n


def backfill(db, root: Path, repo: Path | None = None) -> dict[str, int]:
    """Every ``ab/*/verdict.json`` and ``refequiv/*.json`` under the store root. The environment of an old run is the lock-file pins of
    its candidate commit plus what the host reports now (source ``backfill``: power / thermal / load of that day are not recoverable)."""
    create(db)
    counts = {"ab_runs": 0, "ab_metrics": 0, "refequiv": 0, "bad": 0}
    host = fingerprint()
    for f in sorted((root / "ab").glob("*/verdict.json")):
        try:
            v = json.loads(f.read_text())
            env = {
                **{k: host[k] for k in ("macos", "chip", "mem_gb")},
                **(
                    pins_at(repo, (v.get("cand") or {}).get("commit") or "")
                    if repo
                    else {}
                ),
            }
            counts["ab_metrics"] += ingest_ab(db, v, env=env, env_source="backfill")  # fmt: skip
            counts["ab_runs"] += 1
        except (ValueError, KeyError, OSError):
            counts["bad"] += 1
    for f in sorted((root / "refequiv").glob("*.json")):
        try:
            for i, r in enumerate(json.loads(f.read_text())):
                ingest_refequiv(
                    db, f"{f.stem}:{r.get('mode', i)}", r, source="backfill"
                )
                counts["refequiv"] += 1
        except (ValueError, OSError, AttributeError):
            counts["bad"] += 1
    db.commit()
    return counts
