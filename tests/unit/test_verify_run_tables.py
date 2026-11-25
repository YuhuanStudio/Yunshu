"""Normalized run tables: an A/B verdict and a refequiv result land as rows with their intervals; the backfill reads the files on disk."""

from __future__ import annotations

import json

from yunshu_verify.store import ResultStore, runs

PAIR = {"metric": "decode:prose", "n_pairs": 20, "verdict": "ok", "delta_pct": 0.17, "ci_pct": [-0.86, 1.16], "mde_pct": 1.01, "tol_pct": 2.0,
        "base_median": 78.45, "cand_median": 78.55, "unit": "tok/s", "stopped": "decisive", "residency_pairs": [5, 5, 5, 5]}  # fmt: skip
VERDICT = {
    "run_id": "r1", "label": "t", "model": "m", "suite": "speed", "base": {"commit": "b" * 40}, "cand": {"commit": "c" * 40, "dirty": False},
    "overall": "PASS", "exit_code": 0, "started": 1.0, "ended": 2.0, "gpu_minutes": 3.0, "loads": 2, "rounds": 4, "jobs": ["j1"],
    "stages": [
        {"name": "speed", "status": "PASS", "reasons": [], "numbers": {"pairs": [PAIR], "resident": True}},
        {"name": "conc", "status": "INCONCLUSIVE", "reasons": ["noise"], "numbers": {"cells": [{"metric": "solo_decode_tps", "base_median": 50, "cand_median": 51, "delta_pct": 2, "noise_pct": 13.9, "n": 4, "verdict": "neutral"}], "tol_pct": 5}},
    ],
}  # fmt: skip


def test_an_ab_verdict_becomes_run_stage_and_metric_rows_with_intervals(tmp_path):
    st = ResultStore(tmp_path)
    assert runs.ingest_ab(st.db, VERDICT, env={"macos": "27"}) == 2
    row = st.db.execute(
        "select ci_lo, ci_hi, mde_pct, n, protocol, resident, residencies from ab_metrics where metric='decode:prose'"
    ).fetchone()
    assert row == (-0.86, 1.16, 1.01, 20, "paired", 1, 4)
    assert st.db.execute(
        "select noise_pct, protocol from ab_metrics where metric='solo_decode_tps'"
    ).fetchone() == (13.9, "rounds")
    assert st.db.execute("select overall, cand from ab_runs").fetchone() == (
        "PASS",
        "c" * 40,
    )
    assert json.loads(st.db.execute("select fingerprint from env").fetchone()[0]) == {
        "macos": "27"
    }


def test_backfill_reads_verdict_and_refequiv_files_and_is_idempotent(tmp_path):
    (tmp_path / "ab" / "x").mkdir(parents=True)
    (tmp_path / "ab" / "x" / "verdict.json").write_text(json.dumps(VERDICT))
    (tmp_path / "ab" / "bad").mkdir()
    (tmp_path / "ab" / "bad" / "verdict.json").write_text("{not json")
    (tmp_path / "refequiv").mkdir()
    (tmp_path / "refequiv" / "a-b-m.json").write_text(
        json.dumps(
            [
                {
                    "status": "PASS",
                    "mode": "plain",
                    "model": "m",
                    "dispatch_trace": {
                        "decode": {"equal": True},
                        "prefill": {"equal": True},
                    },
                    "call_counts": {"n_changed": 3},
                    "host_us_per_round": {
                        "diff": {"median": 5.0, "lo": -1.0, "hi": 9.0},
                        "base_median": 410.0,
                        "cand_median": 415.0,
                        "threshold_us": 60.0,
                        "verdict": "same",
                        "reps": 12,
                    },
                    "serial": True,
                    "peak_gb": {"base": 90},
                }
            ]
        )
    )
    st = ResultStore(tmp_path)
    first = st.backfill()
    assert first == {"ab_runs": 1, "ab_metrics": 2, "refequiv": 1, "bad": 1}
    assert st.backfill() == first
    assert st.db.execute("select count(*) from ab_runs").fetchone() == (1,)
    assert st.db.execute(
        "select status, decode_equal, serial, host_hi from refequivs"
    ).fetchone() == ("PASS", 1, 1, 9.0)
    assert st.db.execute(
        "select host_base_us, host_cand_us, host_threshold_us, host_verdict, host_reps from refequivs"
    ).fetchone() == (410.0, 415.0, 60.0, "same", 12)
    assert st.db.execute("select source from env").fetchone() == ("backfill",)


def test_an_older_store_gains_the_refequiv_host_columns(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "old.db")
    db.execute(
        "CREATE TABLE refequivs (run_id TEXT PRIMARY KEY, base TEXT, cand TEXT, model TEXT, mode TEXT, status TEXT, decode_equal INTEGER, "
        "prefill_equal INTEGER, calls_changed INTEGER, host_diff_us REAL, host_lo REAL, host_hi REAL, serial INTEGER, peak_gb TEXT, "
        "wall_s REAL, source TEXT, detail TEXT)"
    )
    runs.create(db)
    cols = {r[1] for r in db.execute("PRAGMA table_info(refequivs)")}
    assert {c for c, _ in runs.REFEQUIV_HOST_COLUMNS} <= cols
    runs.create(db)  # idempotent


def test_the_fingerprint_names_the_host_and_the_pins_of_a_commit(tmp_path, monkeypatch):
    lock = '[[package]]\nname = "mlx"\nversion = "0.99.1"\n\n[[package]]\nname = "mlx-lm"\nversion = "0.50.0"\n'
    monkeypatch.setattr(runs, "_run", lambda *c, **k: lock if c[:1] == ("git",) else "")
    assert runs.pins_at(tmp_path, "abc") == {"mlx": "0.99.1", "mlx_lm": "0.50.0"}
    fp = runs.fingerprint(tmp_path, "abc")
    assert (
        fp["mlx"] == "0.99.1"
        and {"macos", "chip", "mem_gb", "load1", "power", "thermal"} <= fp.keys()
    )


def test_retro_records_keep_their_validity_views(tmp_path):
    f = tmp_path / "results.jsonl"
    f.write_text(json.dumps({"id": "a|e|cold_dec", "batch": "B1", "engine": "e", "cell": "c", "context_tokens": 1024, "conc": 1, "kind": "code", "metric": "cold_dec",
                             "unit": "tok/s", "value": 90.0, "reps": 3, "noise_pct": 0.5, "date": "2026-11-04", "validity": {"strict": False, "ref": True, "strict_failures": ["pinned_versions: x"]}}) + "\n")  # fmt: skip
    st = ResultStore(tmp_path)
    assert runs.ingest_retro(st.db, f) == 1
    assert st.db.execute(
        "select value, strict, ref, failures from retro_records"
    ).fetchone() == (90.0, 0, 1, '["pinned_versions: x"]')


def test_job_peak_memory_and_contention_come_from_the_gpuq_record(
    tmp_path, monkeypatch
):
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "j1.json").write_text(json.dumps({"id": "j1", "priority": 3, "state": "done", "rc": 0, "started": 10.0, "ended": 70.0, "peak_gb": 58.5, "mem_gb": 70.0, "contended": True, "paused": False, "host_swap_mb": 12.0, "job_swap_mb": 0.0, "available_min_mb": 5000.0, "foreign_cpu_mean_pct": 133.0}))  # fmt: skip
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    st = ResultStore(tmp_path / "store")
    assert (
        runs.ingest_jobs(st.db, "r1", ["j1", "gone"]) == 1
    )  # a pruned record is skipped
    assert st.db.execute(
        "select wall_s, peak_gb, mem_gb, contended, foreign_cpu_mean_pct from job_stats"
    ).fetchone() == (60.0, 58.5, 70.0, 1, 133.0)
    v = dict(VERDICT, jobs=["j1"])
    runs.ingest_ab(st.db, v)
    assert st.db.execute(
        "select count(*) from job_stats where run_id='r1'"
    ).fetchone() == (1,)


def test_per_kernel_gpu_time_of_a_perop_result_lands_per_tree_and_phase(tmp_path):
    st = ResultStore(tmp_path)
    res = {"trees": ["/t/base", "/t/cand"], "profiles": [{"decode": {"by_kernel": {"qmv": {"ops": 10, "gpu_us": 55.5}}}, "prefill": {"by_kernel": {}}},
                                                       {"decode": {"by_kernel": {"qmv": {"ops": 10, "gpu_us": 50.0}, "rms": {"ops": 2, "gpu_us": 1.0}}}, "prefill": {"by_kernel": {}}}]}  # fmt: skip
    assert runs.ingest_perop(st.db, "p1", res) == 3
    assert st.db.execute(
        "select gpu_us from kernel_timing where tree='/t/cand' and kernel='qmv'"
    ).fetchone() == (50.0,)
