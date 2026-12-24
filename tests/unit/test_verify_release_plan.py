"""`yunshu-verify release`: the plan builder, the dry-run listing and the resumable run (no GPU, no MLX)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import coverage as cov  # noqa: E402
from yunshu_verify import release  # noqa: E402

GATES = {
    "serve-27b": ("serve-27b.", 45, 65, 20),
    "soak-realistic": ("soak.realistic", 60, 65, 20),
}


def plan(**kw):
    return release.build_plan(
        "a" * 40,
        load_est=lambda e, d: 60.0,
        mem_of=lambda e, d: 30.0,
        gate_table=GATES,
        python="py",
        **kw,
    )


def test_real_catalog_plan_covers_every_focus_check():
    p = plan()
    assert p.problems == [], p.problems
    focus = {f for j in p.jobs for f in j.focus}
    assert focus == {n for n, _, _ in release.FOCUS_CELLS} | {
        n for n, _ in release.FOCUS_GATE
    }
    ids = [j.id for j in p.jobs]
    assert (
        ids[0].startswith("session:qwen3-asr")
        and ids[-1].startswith("gate:")
        and ids[-2] == f"session:{release.M27B}"
    )


def test_plan_jobs_carry_minutes_memory_and_the_existing_commands():
    p = plan(priority=3, label="r1")
    j = next(x for x in p.jobs if x.model == release.Q2B)
    assert j.est_min > 1 and j.mem_gb == 30.0 and j.model_only > 0
    assert (
        j.argv[:6] == ["py", "-m", "yunshu_verify", "gpu", "--tier", "release"]
        and "--priority" in j.argv
        and j.argv[j.argv.index("--priority") + 1] == "3"
    )
    g = p.jobs[-1]
    assert (
        g.kind == "gate" and g.est_min == 105 and "serve-27b,soak-realistic" in g.argv
    )
    assert p.est_min == sum(x.est_min for x in p.jobs) and p.peak_mem_gb == 65.0


def test_dry_run_listing_names_jobs_minutes_and_memory():
    text = "\n".join(release.render(plan()))
    for want in (
        release.M27B,
        "GPU min",
        "mem GB",
        "27b-deploy-checklist",
        "2b-needle",
        "gemma-mcp",
        "asr-corrupt-wav",
        "flashnext-wired-engagement",
    ):
        assert want in text


def test_a_focus_check_no_cell_covers_is_a_problem_not_a_gap(monkeypatch):
    cells = [c for c in cov.load_specs() if c.id != "quality_needle"]
    p = release.build_plan(
        "b" * 40,
        cells=cells,
        load_est=lambda e, d: 1.0,
        mem_of=lambda e, d: 1.0,
        gate_table=GATES,
    )
    assert any("2b-needle" in x for x in p.problems)
    assert (
        release.run_plan(
            p,
            Path("/nonexistent/never-written.json"),
            lambda j: (0, ""),
            log=lambda m: None,
        )
        == 2
    )


def test_a_missing_gate_stage_is_a_problem():
    p = release.build_plan(
        "c" * 40,
        load_est=lambda e, d: 1.0,
        mem_of=lambda e, d: 1.0,
        gate_table={"serve-27b": GATES["serve-27b"]},
    )
    assert any("soak-realistic" in x for x in p.problems)


def test_models_all_adds_the_other_m5_models_and_a_bad_value_is_refused():
    assert len(plan(models="all").jobs) > len(plan().jobs)
    assert any("--models" in x for x in plan(models="nope").problems)


def test_run_resumes_skips_passed_and_stops_nothing_on_a_failure(tmp_path):
    p = plan()
    sf = release.state_path(tmp_path, p.tree)
    ran: list[str] = []
    boom = p.jobs[1].id

    def run1(j):
        ran.append(j.id)
        return (1, "red") if j.id == boom else (0, "ok")

    assert release.run_plan(p, sf, run1, log=lambda m: None) == 1
    assert ran == [j.id for j in p.jobs], "a failure does not stop the independent jobs"
    ran.clear()
    assert release.run_plan(p, sf, run1, log=lambda m: None) == 1 and ran == [], (
        "passed jobs are skipped, a failed one waits for --retry-failed"
    )
    assert (
        release.run_plan(
            p,
            sf,
            lambda j: ran.append(j.id) or (0, "ok"),
            retry_failed=True,
            log=lambda m: None,
        )
        == 0
    )
    assert ran == [boom] and release.read_state(sf)["overall"] == "PASS"


def test_an_interrupted_job_runs_again_and_state_is_per_tree(tmp_path):
    p = plan()
    sf = release.state_path(tmp_path, p.tree)
    release.write_state(
        sf,
        {
            "plan": release.plan_digest(p),
            "jobs": {
                p.jobs[0].id: {"status": "passed"},
                p.jobs[1].id: {"status": "running"},
            },
        },
    )
    ran: list[str] = []
    assert (
        release.run_plan(
            p, sf, lambda j: ran.append(j.id) or (0, ""), log=lambda m: None
        )
        == 0
    )
    assert p.jobs[0].id not in ran and p.jobs[1].id in ran
    assert release.state_path(tmp_path, "d" * 40) != sf


def test_cli_dry_run_prints_the_plan_and_runs_nothing(capsys, monkeypatch):
    from yunshu_verify import cli_parser, queue
    from yunshu_verify import release as rel

    # no checkpoint needed on the machine
    monkeypatch.setattr(queue, "_load_estimate", lambda e, d: 60.0)
    monkeypatch.setattr(queue, "mem_gb", lambda e, d, long=False, rung=0: 30.0)
    monkeypatch.setattr(
        rel,
        "run_plan",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("dry-run must not run")),
    )
    assert cli_parser.main(["release", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "release plan for tree" in out and "session:" in out and "PROBLEM" not in out


def test_a_changed_plan_on_the_same_sha_does_not_reuse_passes(tmp_path):
    p = plan()
    sf = release.state_path(tmp_path, p.tree)
    assert release.run_plan(p, sf, lambda j: (0, "ok"), log=lambda m: None) == 0
    q = plan()
    q.jobs[0].argv = [*q.jobs[0].argv, "--results", "/elsewhere"]
    ran: list[str] = []
    assert (
        release.run_plan(
            q, sf, lambda j: ran.append(j.id) or (0, "ok"), log=lambda m: None
        )
        == 0
    )
    assert ran == [j.id for j in q.jobs], "a different plan reruns everything"


def test_a_changed_priority_keeps_the_passes(tmp_path):
    p = plan()
    sf = release.state_path(tmp_path, p.tree)
    assert release.run_plan(p, sf, lambda j: (0, "ok"), log=lambda m: None) == 0
    r = plan(priority=7, label="other")
    ran: list[str] = []
    assert (
        release.run_plan(
            r, sf, lambda j: ran.append(j.id) or (0, "ok"), log=lambda m: None
        )
        == 0
        and ran == []
    )


def test_release_refuses_a_dirty_tree(capsys, monkeypatch):
    from yunshu_verify import cli_parser, queue, runner
    from yunshu_verify import release as rel

    monkeypatch.setattr(queue, "_load_estimate", lambda e, d: 60.0)
    monkeypatch.setattr(queue, "mem_gb", lambda e, d, long=False, rung=0: 30.0)
    monkeypatch.setattr(runner, "git_state", lambda: ("a" * 40, "main", 1))
    monkeypatch.setattr(
        rel,
        "run_plan",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("a dirty tree must not run")
        ),
    )
    assert cli_parser.main(["release"]) == 2
    assert "uncommitted" in capsys.readouterr().out


def test_a_waived_job_is_not_run_the_rest_goes_on_and_it_stays_visible(tmp_path):
    p = plan()
    sf = release.state_path(tmp_path, p.tree)
    skip = p.jobs[1].id
    ran: list[str] = []
    said: list[str] = []

    def run(j):
        ran.append(j.id)
        return 0, "ok"

    rc = release.run_plan(
        p, sf, run, waive={skip: "disk full"}, waived_by="lead", log=said.append
    )
    assert rc == 0 and skip not in ran and len(ran) == len(p.jobs) - 1
    assert any(f"WAIVED, not checked: {skip}: disk full (by lead)" == m for m in said)
    assert release.read_state(sf)["jobs"][skip]["status"] == "waived"
    # the next run without the waiver checks it
    ran.clear()
    assert release.run_plan(p, sf, run, log=said.append) == 0 and ran == [skip]


def test_a_waiver_without_reason_signer_or_job_runs_nothing(tmp_path):
    p = plan()
    sf = release.state_path(tmp_path, p.tree)
    for waive, by in (
        ({p.jobs[0].id: ""}, "lead"),
        ({p.jobs[0].id: "why"}, ""),
        ({"no:such": "why"}, "lead"),
    ):
        ran: list[str] = []
        rc = release.run_plan(
            p,
            sf,
            lambda j, ran=ran: ran.append(j.id) or (0, ""),
            waive=waive,
            waived_by=by,
            log=lambda m: None,
        )
        assert rc == 2 and ran == []
