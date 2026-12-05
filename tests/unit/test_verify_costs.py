"""costs.table: GPU minutes by gate kind and model, failures ranked by cause, superseded cancels, base re-measurement."""

import json

import pytest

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
    _job(
        tmp_path,
        "1124-c",
        "verify2-refequiv-m1-aaaaaaa-ddddddd",
        "done",
        0,
        200,
        1300,
        1900,
    )
    # the same base measured again
    _job(
        tmp_path,
        "1124-e",
        "verify2-refequiv-m1-aaaaaaa-eeeeeee",
        "done",
        0,
        200,
        1900,
        2500,
    )
    _job(tmp_path, "1124-d", "ab-verify2-x-a0.a1", "done", 0, 0, 0, 600)
    t = costs.table(
        costs.load_jobs(tmp_path, "1124"), tmp_path / "logs", ["m1"], results=tmp_path
    )
    row = t["rows"]["refequiv | m1"]
    assert (row["done"], row["failed"], row["cancelled"]) == (20.0, 10.0, 1.0)
    assert (
        row["n_superseded"] == 1
    )  # a later refequiv of m1 was submitted after the cancelled one
    assert abs(row["base_remeasured"] - 10 * 2 / 3) < 1e-9
    assert t["causes"][0][0] == "prefill dispatch trace differs"
    assert t["total"]["jobs"] == 5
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
        return {
            "env": env,
            "cwd": "/x/snapshots/abc123",
            "state": state,
            "rc": rc,
            "submitted": 500,
            "started": 1000,
            "ended": 1000 + mins * 60,
            "pauses": [],
            **kw,
        }

    t = costs.by_line(
        [
            j("line-a", "done", 0, 30),
            j("line-a", "failed", 1, 10),
            j("line-a", "cancelled", None, 5),
            j(None, "done", 0, 20),
        ]
    )
    a = t["line-a"]
    assert (a["jobs"], a["useful"], a["failed"], a["cancelled"]) == (3, 30, 10, 5)
    assert abs(a["useful_share"] - 30 / 45) < 1e-9
    assert t["abc123"]["useful"] == 20  # no YV_LINE: the snapshot directory names it
    assert "line-a" in costs.render(
        {
            "total": costs.table([], __import__("pathlib").Path("."), [])["total"],
            "rows": {},
            "causes": [],
            "lines": t,
        },
        "1125",
    )


def test_ledger_splits_each_day_by_purpose_and_prints_the_wasted_share(tmp_path):
    # first measurement of that base: 2/3 is control
    _job(
        tmp_path, "1101-a", "verify2-refequiv-m1-aaaaaaa-bbbbbbb", "done", 0, 0, 0, 600
    )
    # a harness failure
    _job(
        tmp_path,
        "1101-b",
        "yv-ab-m",
        "failed",
        1,
        0,
        700,
        820,
        "boom\nValueError: no\n",
    )
    _job(tmp_path, "1102-c", "yv-ab-m", "cancelled", None, 0, 0, 60)
    # the same base again: re-measure
    _job(
        tmp_path,
        "1102-d",
        "verify2-refequiv-m1-aaaaaaa-ccccccc",
        "done",
        0,
        0,
        900,
        1080,
    )
    # a verdict
    _job(
        tmp_path,
        "1102-e",
        "verify2-refequiv-m1-aaaaaaa-ddddddd",
        "failed",
        1,
        0,
        1100,
        1160,
        "prefill dispatch trace: DIFFERENT\n",
    )
    _job(tmp_path, "1102-f", "dense1-x", "timeout", -2, 0, 1200, 1260)
    led = costs.ledger(tmp_path, 7, results=tmp_path)
    assert list(led) == ["1101", "1102"]
    d1, d2 = led["1101"], led["1102"]
    assert (d1["useful"], d1["control"], d1["remeasure"], d1["failed"]) == (
        pytest.approx(10 / 3),
        pytest.approx(20 / 3),
        0.0,
        2.0,
    )
    # the timeout is a failure
    assert (
        d2["cancelled"],
        d2["remeasure"],
        d2["useful"],
        d2["verdict"],
        d2["failed"],
    ) == (1.0, pytest.approx(2.0), pytest.approx(1.0), 1.0, 1.0)
    assert list(costs.ledger(tmp_path, 1, results=tmp_path)) == ["1102"]
    text = costs.render_ledger(led)
    assert (
        "| 1101 | 2 | 12 | 3 | 7 | 0 | 0 | 0 | 2 | 0 | 0 | 17% |" in text
        and "| total |" in text
    )


def _run_dir(tmp_path, run, job, arms, secs):
    """One A/B run directory: state.json, the job's spec and events (per-arm load + cell seconds)."""
    d = tmp_path / "ab" / run
    d.mkdir(parents=True)
    spec = {
        "model": "m1",
        "arms": [
            {
                "name": n,
                "tree": t,
                "cells": ["c1"],
                "env": {},
                "proc_env": {},
                "python": None,
            }
            for n, t in arms
        ],
    }
    (d / "a0.spec.json").write_text(json.dumps(spec))
    ev = []
    for n, _ in arms:
        ev += [
            {"t": "session", "arm": n, "load_s": secs[n][0]},
            {"t": "cell", "arm": n, "wall_s": secs[n][1]},
        ]
    (d / "a0.events.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    (d / "state.json").write_text(
        json.dumps(
            {
                "run_id": run,
                "model": "m1",
                "jobs": {"a0": {"job": job, "events": str(d / "a0.events.jsonl")}},
            }
        )
    )


def test_ledger_counts_a_base_arm_an_earlier_run_measured_as_remeasure_exactly(
    tmp_path,
):
    _job(tmp_path, "1101-a", "ab-x-a0", "done", 0, 0, 0, 600)
    _job(tmp_path, "1101-b", "ab-y-a0", "done", 0, 0, 700, 1300)
    # base 100 s of 400 s: a quarter of the job
    arms = {"base": (10, 90), "cand": (10, 290)}
    _run_dir(tmp_path, "run1", "1101-a", [("base", "T0"), ("cand", "T1")], arms)
    # same base tree + cells, another run
    _run_dir(tmp_path, "run2", "1101-b", [("base", "T0"), ("cand", "T2")], arms)
    led = costs.ledger(tmp_path, 1, results=tmp_path)["1101"]
    assert led["control"] == pytest.approx(2.5)  # the first base arm is needed
    assert led["remeasure"] == pytest.approx(2.5)  # the second one was already measured
    assert led["useful"] == pytest.approx(15.0)  # both candidates
    assert led["jobs"] == 2


def test_an_aa_run_repeats_the_tree_on_purpose(tmp_path):
    _job(tmp_path, "1101-a", "ab-x-a0", "done", 0, 0, 0, 600)
    _job(tmp_path, "1101-b", "ab-keeper-aa-speed-a0", "done", 0, 0, 700, 1300)
    arms = {"base": (10, 90), "cand": (10, 290)}
    _run_dir(tmp_path, "run1", "1101-a", [("base", "T0"), ("cand", "T1")], arms)
    _run_dir(tmp_path, "run2", "1101-b", [("base", "T0"), ("cand", "T1")], arms)
    led = costs.ledger(tmp_path, 1, results=tmp_path)["1101"]
    # first base 2.5 + the repeated job 10
    assert led["remeasure"] == 0.0 and led["control"] == pytest.approx(12.5)


def test_paired_jobs_with_other_workloads_are_not_remeasures_and_a_contended_timing_job_is_discarded(
    tmp_path,
):
    arms = {"base": (10, 90), "cand": (10, 290)}
    for i, (jid, wl) in enumerate(
        [("1101-a", "decode"), ("1101-b", "decode"), ("1101-c", "ttft")]
    ):
        _job(
            tmp_path, jid, f"ab-x{i}-speed.pairs", "done", 0, 0, i * 700, i * 700 + 600
        )
        _run_dir(tmp_path, f"run{i}", jid, [("base", "T0"), ("cand", "T1")], arms)
        d = tmp_path / "ab" / f"run{i}"
        (d / "a0.spec.json").write_text(
            json.dumps(
                {
                    **json.loads((d / "a0.spec.json").read_text()),
                    "workloads": [{"kind": wl}],
                }
            )
        )
        st = json.loads((d / "state.json").read_text())
        # a paired job is named speed.pairs
        st["jobs"]["speed.pairs"] = st["jobs"].pop("a0")
        if jid == "1101-b":
            st["jobs"]["speed.pairs"].update(timing=True, contended=True)
        (d / "state.json").write_text(json.dumps(st))
    led = costs.ledger(tmp_path, 1, results=tmp_path)["1101"]
    # b: contended timing, whatever it repeated
    assert led["discarded"] == pytest.approx(10.0)
    # c has other workloads than a: not the same measurement
    assert led["remeasure"] == 0.0
    assert led["control"] + led["useful"] == pytest.approx(20.0)


def test_a_refequiv_served_from_the_base_cache_has_no_base_to_remeasure(tmp_path):
    out = tmp_path / "r.json"
    out.write_text(
        json.dumps(
            [
                {"mode": "mtp", "wall_s": 100.0, "base_cache": "hit"},
                {"mode": "dflash", "wall_s": 100.0},
            ]
        )
    )
    _job(
        tmp_path, "1101-a", "verify2-refequiv-m1-aaaaaaa-bbbbbbb", "done", 0, 0, 0, 600
    )
    _job(
        tmp_path,
        "1101-b",
        "verify2-refequiv-m1-aaaaaaa-ccccccc",
        "done",
        0,
        0,
        700,
        1300,
    )
    for jid in ("1101-a", "1101-b"):
        p = tmp_path / "jobs" / f"{jid}.json"
        p.write_text(
            json.dumps({**json.loads(p.read_text()), "cmd": ["x", "--out", str(out)]})
        )
    led = costs.ledger(tmp_path, 1, results=tmp_path)["1101"]
    # half of each job ran a live base (2/3 of that half is base + control): 10 x 0.5 x 2/3 each; the second is the same base again
    assert led["control"] == pytest.approx(10 / 3) and led[
        "remeasure"
    ] == pytest.approx(10 / 3)


def test_rounds_of_one_run_are_not_remeasures(tmp_path):
    _job(tmp_path, "1101-a", "ab-x-a0", "done", 0, 0, 0, 600)
    _job(tmp_path, "1101-b", "ab-x-a1", "done", 0, 0, 700, 1300)
    arms = {"base": (10, 90), "cand": (10, 290)}
    _run_dir(tmp_path, "run1", "1101-a", [("base", "T0"), ("cand", "T1")], arms)
    d = tmp_path / "ab" / "run1"  # a second round (job a1) of the same run
    (d / "a1.spec.json").write_text((d / "a0.spec.json").read_text())
    (d / "a1.events.jsonl").write_text((d / "a0.events.jsonl").read_text())
    st = json.loads((d / "state.json").read_text())
    st["jobs"]["a1"] = {"job": "1101-b", "events": str(d / "a1.events.jsonl")}
    (d / "state.json").write_text(json.dumps(st))
    assert costs.ledger(tmp_path, 1, results=tmp_path)["1101"]["remeasure"] == 0.0


@pytest.mark.parametrize(
    "state,rc,log,extra,want",
    [
        ("cancelled", None, "", {"cancel_reason": "memory for p>=0 work"}, "preempted"),
        ("cancelled", None, "", {}, "cancelled"),
        ("timeout", -2, "KeyboardInterrupt\n", {"timeout_s": 600}, "timeout"),
        ("stalled", -2, "x\n", {}, "timeout"),
        ("failed", 3, "FAILED: c base.r0 INFRA: ReadTimeout: timed out\n", {}, "infra"),
        ("failed", 1, "prefill dispatch trace: DIFFERENT, 1 vs 2\n", {}, "verdict"),
        (
            "failed",
            2,
            "refusing to submit: the interpreter cannot run\n",
            {},
            "harness",
        ),
        (
            "failed",
            1,
            "SKIPPED [1] t.py:1: could not import 'm': No module named 'm'\n"
            + "x\n" * 70
            + "5 failed, 19485 passed, 210 skipped in 305s\n",
            {},
            "verdict",
        ),
        (
            "failed",
            4,
            "cell seeded_cold_equals_warm INCONCLUSIVE\nsession verdict: 1 INCONCLUSIVE: seeded_cold_equals_warm\n",
            {},
            "verdict",
        ),
        ("failed", 1, "something unknown\n", {}, "other"),
    ],
)
def test_classify_names_the_class_of_every_lost_job(
    tmp_path, state, rc, log, extra, want
):
    _job(tmp_path, "1101-a", "ab-x-a0", state, rc, 0, 0, 120, log)
    job = {**json.loads((tmp_path / "jobs" / "1101-a.json").read_text()), **extra}
    assert costs.classify(job, tmp_path / "logs")[0] == want


def test_a_cancel_followed_by_a_newer_job_of_the_gate_is_superseded(tmp_path):
    _job(tmp_path, "1101-a", "ab-x-a0", "cancelled", None, 0, 0, 120)
    _job(tmp_path, "1101-b", "ab-x-a0", "done", 0, 50, 200, 300)
    _job(tmp_path, "1101-c", "ab-z-a0", "failed", 1, 0, 400, 460, "ValueError: x\n")
    top = costs.causes(tmp_path, 1)
    assert [(r["class"], r["jobs"], r["min"]) for r in top] == [
        ("superseded", 1, 2.0),
        ("other", 1, 1.0),
    ]
    assert "| 1 | 2 | 1 | superseded |" in costs.render_causes(top)


def test_gpuq_ledger_subcommand_prints_the_table(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    _job(tmp_path, "1101-a", "yv-ab-m", "done", 0, 0, 0, 600)
    repo = Path(__file__).resolve().parents[2]
    out = subprocess.run(
        [sys.executable, str(repo / "scripts/dev/gpuq.py"), "ledger", "--days", "3"],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "GPUQ_DIR": str(tmp_path),
            "PYTHONPATH": str(repo / "python"),
        },
    )
    assert (
        out.returncode == 0
        and "| 1101 | 1 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0% |" in out.stdout
    ), out.stderr
