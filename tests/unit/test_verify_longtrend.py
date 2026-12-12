"""The long trend command: merged stages, bounded and resumable argv, plan minutes from history and the stored base, memory declared from
measured peaks (hermetic: tmp result and queue dirs, no GPU, no MLX)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import ab, basereuse, jobest, paths  # noqa: E402
from yunshu_verify import longtrend as lt

M27B = lt.MODELS["27b"]
CELLS = list(ab.STAGES["speed_long"]["cells"])
ARMS = [CELLS, CELLS]


def test_ttft_long_is_merged_into_long_speed_and_never_run_twice():
    stages, notes = lt.merge_suites(("long-speed", "ttft-long"))
    assert (
        stages == ["speed_long"]
        and len(notes) == 1
        and "speed_ttft_long merged into speed_long" in notes[0]
    )
    assert lt.merge_suites() == (["speed_long"], [])
    # alone it is the whole request
    assert lt.merge_suites(("ttft-long",))[0] == ["speed_ttft_long"]


def test_argv_keeps_base_reuse_on_and_bounds_the_chunks():
    a = SimpleNamespace(chunk_min=None, results=paths.RESULTS)
    c = lt.argv("27b", "v0.1.7", "main", "1126", a)
    assert "--no-base-reuse" not in c and "--detach" in c
    assert (
        c[c.index("--chunk-min") + 1] == "120"
        and c[c.index("--suite") + 1] == "speed_long"
    )
    assert (
        c[c.index("--model") + 1] == M27B
        and c[c.index("--label") + 1] == "longtrend-27b-1126"
    )
    a.chunk_min = 45.0
    assert (
        lt.argv("fn", "b", "c", "1126", a)[
            lt.argv("fn", "b", "c", "1126", a).index("--chunk-min") + 1
        ]
        == "45"
    )


def write_job(
    results: Path,
    jobs: Path,
    run: str,
    key: str,
    model: str,
    gpu_s: float,
    peak: float | None,
    **flags,
):
    d = results / "ab" / run
    d.mkdir(parents=True, exist_ok=True)
    st = (
        json.loads((d / "state.json").read_text())
        if (d / "state.json").exists()
        else {"jobs": {}}
    )
    st["jobs"][key] = {
        "final": True,
        "complete": True,
        "timing": True,
        "gpu_s": gpu_s,
        "job": f"j-{run}-{key}",
        **flags,
    }
    (d / "state.json").write_text(json.dumps(st))
    (d / f"{key}.spec.json").write_text(
        json.dumps({"model": model, "arms": [{"cells": CELLS}, {"cells": CELLS}]})
    )
    jobs.mkdir(parents=True, exist_ok=True)
    if peak is not None:
        (jobs / f"j-{run}-{key}.json").write_text(
            json.dumps({"peak_gb": peak, "mem_gb": 70})
        )


def test_memory_is_declared_from_the_highest_measured_peak_swap_runs_included(tmp_path):
    res, jobs = tmp_path / "res", tmp_path / "jobs"
    # a paused run: its peak still counts
    write_job(res, jobs, "r1", "a0.a1", M27B, 3500, 82.8, paused=True)
    write_job(res, jobs, "r1", "a0.a2", M27B, 3600, 90.3)
    write_job(res, jobs, "r2", "a0.a1", "other-model", 100, 99.0)
    peaks = jobest.peak_history(res, jobs, M27B, timing=True)
    mem, why = jobest.measured_mem_gb(ARMS, peaks, 70.0)
    assert mem == 95.0 and "90.3" in why and "catalog 70" in why  # ceil(90.3 x 1.05)
    # a larger catalog reservation stays
    assert jobest.measured_mem_gb(ARMS, peaks, 100.0)[0] == 100.0
    assert jobest.measured_mem_gb(ARMS, {}, 70.0) == (
        70.0,
        "no peak history: catalog reservation",
    )
    write_job(res, jobs, "r3", "a0.a1", M27B, 10, 140.0)
    # capped at the queue budget
    assert (
        jobest.measured_mem_gb(
            ARMS, jobest.peak_history(res, jobs, M27B, timing=True), 70.0
        )[0]
        == 100.0
    )
    assert (
        "swap risk"
        in jobest.measured_mem_gb(
            ARMS, jobest.peak_history(res, jobs, M27B, timing=True), 100.0
        )[1]
    )


def test_timing_history_still_drops_contended_runs(tmp_path):
    res, jobs = tmp_path / "res", tmp_path / "jobs"
    write_job(res, jobs, "r1", "a0.a1", M27B, 3500, 80.0, contended=True)
    write_job(res, jobs, "r1", "a0.a2", M27B, 3000, 80.0)
    assert jobest.job_history(res, M27B, timing=True) == {
        jobest.signature(ARMS): [3000.0]
    }


def store(root: Path, model: str, base: str, cell: str, rnd: int, age_s: float = 0.0):
    d = root / f"{model}-{cell}-{rnd}"
    d.mkdir(parents=True)
    (d / "record.json").write_text(
        json.dumps(
            {
                "cell": cell,
                "events": [{"t": "cell"}],
                "model": model,
                "base": base,
                "round": rnd,
                "created": time.time() - age_s,
            }
        )
    )


def test_stored_rounds_need_every_cell_and_a_valid_timing_age(tmp_path):
    root = tmp_path / "base"
    for r in (0, 1):
        for c in CELLS:
            store(root, M27B, "abc", c, r)
    store(root, M27B, "abc", CELLS[0], 2)  # round 2 is missing two cells
    for c in CELLS:
        store(root, M27B, "abc", c, 3, age_s=48 * 3600)  # too old for a timing cell
        store(root, "other", "abc", c, 4)
        store(root, M27B, "zzz", c, 5)  # another base
    assert basereuse.stored_rounds(
        root, M27B, "abc", CELLS, time.time(), 24 * 3600
    ) == {0, 1}


def test_plan_prints_gpu_minutes_from_history_and_halves_a_reused_round(
    tmp_path, monkeypatch
):
    res, jobs = tmp_path / "res", tmp_path / "jobs"
    for i, s in enumerate((3600, 3600, 3600)):
        write_job(res, jobs, f"r{i}", "a0.a1", M27B, s, 80.0)
    root = tmp_path / "base"
    for c in CELLS:
        store(root, M27B, "abc", c, 0)
    monkeypatch.setattr(basereuse, "ROOT", root)
    cat = {M27B: {"id": M27B, "mem_gb": 46, "mem_gb_long": 70}}
    p = lt.plan_model(res, jobs, "27b", "abc", ["speed_long"], {}, cat)
    assert (
        p["round_min"] == 60
        and p["base_rounds_stored"] == [0]
        and p["gpu_min"] == 30 + 3 * 60
    )
    # ceil(80 x 1.05); 210 min over 120-min chunks
    assert p["mem_gb"] == 84.0 and p["chunks"] == 2
    text = lt.render([p], [], ["speed_long"])
    assert (
        "210 GPU min" in text
        and "declares 84 GB" in text
        and "total about 210 GPU min (3.5 h)" in text
    )
    none = lt.plan_model(
        res,
        jobs,
        "fn",
        "",
        ["speed_long"],
        {c: 600.0 for c in CELLS},
        {lt.MODELS["fn"]: {"id": lt.MODELS["fn"], "mem_gb": 60}},
    )
    assert (
        none["round_min_why"].startswith("declared cell estimates")
        and none["base_rounds_stored"] == []
    )
    assert none["round_min"] == (6 * 600 + 2 * 300) / 60


def test_job_mem_gb_uses_the_history_and_tolerates_an_unreadable_store(tmp_path):
    from yunshu_verify import abrun

    res, jobs = tmp_path / "res", tmp_path / "jobs"
    write_job(res, jobs, "r1", "a0.a1", M27B, 3500, 90.3)
    me = SimpleNamespace(
        entry={"id": M27B, "mem_gb": 46, "mem_gb_long": 70},
        a=SimpleNamespace(models_dir=None),
        long_ctx=True,
        dir=res / "ab" / "x",
        gq=SimpleNamespace(jobs_dir=jobs),
    )
    assert (
        abrun.Runner.job_mem_gb(me, [{"cells": CELLS}, {"cells": CELLS}], True)[0]
        == 95.0
    )
    me.gq = SimpleNamespace()  # no jobs_dir: history unreadable
    assert abrun.Runner.job_mem_gb(me, [{"cells": CELLS}], True) == (
        70.0,
        "history unreadable: catalog reservation",
    )


def test_a_peak_whose_margin_exceeds_the_cap_says_swap_risk_whatever_is_declared():
    peaks = {jobest.signature(ARMS): [98.0]}
    mem, why = jobest.measured_mem_gb(ARMS, peaks, 70.0)
    assert mem == 100.0 and "swap risk" in why


def test_a_job_with_a_memory_cell_is_declared_from_the_peaks_of_any_job_that_ran_that_ladder():
    """fv2-aa-27b-1201 (identity, speed, conc, speed_ttft_long, memory on 27B): no job of that shape on record, so the 70 GB catalog reservation was declared and gpuq saw 82 GB (OVERRUN,
    swap 5.8 GB). The memory ladder sets a job's peak: earlier 27B jobs of other shapes that shared ab_memory peaked 75 GB."""
    mine = [["ab_smoke", "ab_identity", "ab_memory"], ["ab_smoke", "ab_memory"]]
    other = json.dumps([["ab_smoke", "ab_memory"], ["ab_smoke", "ab_memory"]])
    unrelated = json.dumps([["ab_smoke", "ab_identity"]])
    mem, why = jobest.measured_mem_gb(mine, {other: [75.0], unrelated: [95.0]}, 70.0)
    # the unrelated job's peak is not borrowed
    assert mem == 79.0 and "measured peak 75.0 GB" in why
    assert jobest.measured_mem_gb(mine, {unrelated: [95.0]}, 70.0) == (
        70.0,
        "no peak history: catalog reservation",
    )
    # no memory cell: nothing to borrow
    assert jobest.measured_mem_gb([["ab_smoke"]], {other: [75.0]}, 70.0)[0] == 70.0
    shaped = json.dumps([[["ab_memory"]], {"rounds": 2}])
    # a timing shape's base cell list counts too
    assert jobest.measured_mem_gb(mine, {shaped: [80.0]}, 70.0)[0] == 84.0


def test_enough_peak_history_overrides_a_larger_catalog_reservation():
    # s26-fn-moe2 12-13: catalog 101 GB, 16 jobs peaked at most 66.3 GB; 101 GB never fit beside the 16 GB production reserve
    sig = jobest.signature(ARMS)
    mem, why = jobest.measured_mem_gb(ARMS, {sig: [60.5, 62.0, 66.3]}, 101.0)
    assert (
        mem == 70.0 and "66.3" in why and "catalog 101 not needed" in why
    )  # ceil(66.3 x 1.05)
    # thinner history keeps the catalog reservation
    assert jobest.measured_mem_gb(ARMS, {sig: [60.5, 66.3]}, 101.0)[0] == 101.0
