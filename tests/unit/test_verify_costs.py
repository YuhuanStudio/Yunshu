"""costs.table: GPU minutes by gate kind and model, failures ranked by cause, superseded cancels, base re-measurement."""

import json

from yunshu_verify import costs


def _job(tmp_path, jid, label, state, rc, sub, st, en, log=""):
    (tmp_path / "jobs").mkdir(exist_ok=True)
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "jobs" / f"{jid}.json").write_text(
        json.dumps(
            {
                "id": jid,
                "label": label,
                "state": state,
                "rc": rc,
                "submitted": sub + 1000,
                "started": st + 1000,
                "ended": en + 1000,
                "pauses": [],
            }
        )
    )
    (tmp_path / "logs" / f"{jid}.log").write_text(log)


def test_table_splits_done_failed_cancelled_and_names_the_cause(tmp_path):
    _job(
        tmp_path,
        "1124-a",
        "verify2-refequiv-m1-aaa-bbb",
        "cancelled",
        None,
        0,
        600,
        660,
    )
    _job(
        tmp_path,
        "1124-b",
        "verify2-refequiv-m1-aaa-ccc",
        "failed",
        1,
        100,
        700,
        1300,
        "prefill dispatch trace: DIFFERENT, 1 vs 2",
    )
    _job(tmp_path, "1124-c", "verify2-refequiv-m1-aaa-ddd", "done", 0, 200, 1300, 1900)
    _job(tmp_path, "1124-d", "ab-verify2-x-a0.a1", "done", 0, 0, 0, 600)
    t = costs.table(costs.load_jobs(tmp_path, "1124"), tmp_path / "logs", ["m1"])
    row = t["rows"]["refequiv | m1"]
    assert (row["done"], row["failed"], row["cancelled"]) == (10.0, 10.0, 1.0)
    assert (
        row["n_superseded"] == 1
    )  # a later refequiv of m1 was submitted after the cancelled one
    assert abs(row["base_remeasured"] - 10 * 2 / 3) < 1e-9
    assert t["causes"][0][0] == "prefill dispatch trace differs"
    assert t["total"]["jobs"] == 4
    assert "refequiv" in costs.render(t, "1124")


def test_gpu_idle_needs_nothing_running_jobs_waiting_and_a_long_idle():
    NOW = 10_000.0
    done = {"state": "done", "started": NOW - 5000, "ended": NOW - 4000}
    waiting = {"state": "pending", "id": "w", "submitted": NOW - 3000}
    assert costs.gpu_idle([done, waiting], NOW)["pending"] == 1
    assert costs.gpu_idle([done, waiting, {"state": "running"}], NOW) is None
    assert costs.gpu_idle([done], NOW) is None  # nothing waits
    assert (
        costs.gpu_idle([{**done, "ended": NOW - 100}, waiting], NOW) is None
    )  # idle only 100 s


def test_by_line_splits_useful_failed_cancelled_per_submitting_line():
    def j(line, state, rc, mins, **kw):
        env = {"YV_LINE": line} if line else {}
        return {"env": env, "cwd": "/x/snapshots/abc123", "state": state, "rc": rc, "submitted": 500, "started": 1000, "ended": 1000 + mins * 60, "pauses": [], **kw}

    t = costs.by_line(
        [j("line-a", "done", 0, 30), j("line-a", "failed", 1, 10), j("line-a", "cancelled", None, 5), j(None, "done", 0, 20)]
    )
    a = t["line-a"]
    assert (a["jobs"], a["useful"], a["failed"], a["cancelled"]) == (3, 30, 10, 5)
    assert abs(a["useful_share"] - 30 / 45) < 1e-9
    assert t["abc123"]["useful"] == 20  # no YV_LINE: the snapshot directory names it
    assert "line-a" in costs.render({"total": costs.table([], __import__("pathlib").Path("."), [])["total"], "rows": {}, "causes": [], "lines": t}, "1125")


def test_ledger_splits_each_day_by_purpose_and_prints_the_wasted_share(tmp_path):
    _job(tmp_path, "1101-a", "yv-ab-m", "done", 0, 0, 0, 600)  # ab: half of it re-measures the base
    _job(tmp_path, "1101-b", "yv-ab-m", "failed", 1, 0, 0, 120)
    _job(tmp_path, "1102-c", "yv-ab-m", "cancelled", None, 0, 0, 60)
    _job(tmp_path, "1102-d", "dense1-x", "done", 0, 0, 0, 180)
    led = costs.ledger(tmp_path, 7)
    assert list(led) == ["1101", "1102"]
    assert (led["1101"]["useful"], led["1101"]["remeasure"], led["1101"]["failed"]) == (5.0, 5.0, 2.0)
    assert (led["1102"]["cancelled"], led["1102"]["useful"]) == (1.0, 3.0)
    assert list(costs.ledger(tmp_path, 1)) == ["1102"]
    text = costs.render_ledger(led)
    assert "| 1101 | 2 | 12 | 5 | 5 | 2 | 0 | 0 | 58% |" in text


def test_gpuq_ledger_subcommand_prints_the_table(tmp_path):
    import os, subprocess, sys
    from pathlib import Path

    _job(tmp_path, "1101-a", "yv-ab-m", "done", 0, 0, 0, 600)
    repo = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, str(repo / "scripts/dev/gpuq.py"), "ledger", "--days", "3"],
                         capture_output=True, text=True, env={**os.environ, "GPUQ_DIR": str(tmp_path), "PYTHONPATH": str(repo / "python")})
    assert out.returncode == 0 and "| 1101 | 1 | 10 | 5 | 5 | 0 | 0 | 0 | 50% |" in out.stdout, out.stderr
