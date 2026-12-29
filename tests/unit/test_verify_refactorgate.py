from yunshu_verify import abrun
from yunshu_verify import refactorgate as rg


def test_declaring_lossless():
    assert rg.declares_lossless("refactor(driver): split decode\n\nbody")
    assert rg.declares_lossless("Refactor: move x")
    assert rg.declares_lossless("kernels: fuse\n\nLossless: yes\n")
    assert not rg.declares_lossless("fix: refactor the thing later")
    assert not rg.declares_lossless("")


def test_speed_stages_dropped_only_when_every_mode_passes_without_speed_pairs():
    stages = ["smoke", "identity", "speed", "conc"]
    ok = [
        {"status": "PASS", "speed_pairs": False},
        {"status": "PASS", "speed_pairs": False},
    ]
    kept, why = rg.stages_after_gate(stages, ok)
    assert kept == ["smoke", "identity"] and "skipped" in why
    kept, _ = rg.stages_after_gate(stages, [{"status": "PASS", "speed_pairs": True}])
    assert kept == stages
    assert rg.stages_after_gate(stages, [])[0] == stages


def _ns(**kw):
    import argparse

    d = dict(
        base="main",
        cand="x",
        model="m",
        suite="smoke,identity,speed",
        env=[],
        cand_env=[],
        base_env=[],
        models_dir=None,
        refactor=False,
        no_refequiv=False,
        priority=3,
    )
    d.update(kw)
    return argparse.Namespace(**d)


def _fake(monkeypatch, message, results, rc=0):
    from types import SimpleNamespace

    from yunshu_verify import cli, cli_ab

    monkeypatch.setattr(
        abrun,
        "resolve_arm",
        lambda name, *a, **k: SimpleNamespace(
            commit=("b" if name == "base" else "c") * 40
        ),
    )
    monkeypatch.setattr(
        abrun,
        "git",
        lambda *a, **k: message if a[0] == "log" else f"tree-of-{a[-1]}",
    )
    calls = []

    def fake(ns):
        calls.append(ns)
        ns.refequiv_results = results
        return rc

    monkeypatch.setattr(cli_ab, "cmd_refequiv", fake)
    return cli, calls


def test_a_declared_refactor_runs_refequiv_first_and_skips_speed(monkeypatch):
    cli, calls = _fake(
        monkeypatch, "refactor: split", [{"status": "PASS", "speed_pairs": False}]
    )
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a, **k: False)
    a = _ns()
    assert cli._refactor_gate(a) is None and len(calls) == 1
    assert a.suite == "smoke,identity"


def test_a_failed_refequiv_ends_the_run_and_an_ordinary_commit_skips_the_gate(
    monkeypatch,
):
    cli, calls = _fake(monkeypatch, "refactor: split", [{"status": "FAIL"}], rc=1)
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a, **k: False)
    assert cli._refactor_gate(_ns()) == 1
    cli, calls = _fake(monkeypatch, "perf: faster", [])
    a = _ns()
    assert (
        cli._refactor_gate(a) is None
        and calls == []
        and a.suite == "smoke,identity,speed"
    )
    cli, calls = _fake(monkeypatch, "refactor: x", [])
    assert cli._refactor_gate(_ns(cand_env=["A=1"])) is None and calls == []


def test_a_requested_speed_suite_is_not_replaced_by_refequiv_when_the_runtime_may_differ(
    monkeypatch,
):
    """11-26: base and cand many commits / an MLX version apart: refequiv said 'different' and the speed cells never ran."""
    cli, calls = _fake(monkeypatch, "refactor: split", [{"status": "FAIL"}], rc=1)
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a, **k: True)
    a = _ns()
    assert (
        cli._refactor_gate(a) is None
        and calls == []
        and a.suite == "smoke,identity,speed"
    )
    # a suite with no speed stage still gets the gate, and --refactor asks for it explicitly
    assert cli._refactor_gate(_ns(suite="smoke,identity")) == 1 and len(calls) == 1
    assert cli._refactor_gate(_ns(refactor=True)) == 1 and len(calls) == 2


def _res(status="PASS", pairs=False, decode=True, prefill=True):
    return {
        "status": status,
        "speed_pairs": pairs,
        "dispatch_trace": {"decode": {"equal": decode}, "prefill": {"equal": prefill}},
    }


def test_equivalent_everywhere_skips_pairs_for_an_undeclared_commit_only_when_all_proofs_hold():
    assert rg.equivalent_everywhere([_res(), _res()], runtime_differs=False)
    assert not rg.equivalent_everywhere([], runtime_differs=False)
    assert not rg.equivalent_everywhere(
        [_res()], runtime_differs=True
    )  # kernel body / lock may differ under an identical trace
    assert not rg.equivalent_everywhere([_res(), _res(decode=False)], False)
    assert not rg.equivalent_everywhere([_res(prefill=False)], False)
    assert not rg.equivalent_everywhere([_res(pairs=True)], False)
    assert not rg.equivalent_everywhere([_res(status="INCONCLUSIVE")], False)
    assert not rg.equivalent_everywhere(
        [
            {
                "status": "PASS",
                "speed_pairs": False,
                "dispatch_trace": {"prefill": {"equal": True}},
            }
        ],
        False,
    )  # a missing decode trace proves nothing


def test_the_proxy_gate_skips_every_speed_stage_of_an_undeclared_commit_with_identical_traces(
    monkeypatch,
):
    cli, calls = _fake(monkeypatch, "perf: touch up", [_res(), _res()])
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a, **k: False)
    a = _ns(suite="smoke,identity,speed,conc")
    cli._prefill_proxy_gate(a)
    assert a.skip_stages == ("speed", "conc")
    # a differing runtime (kernel source) keeps the pairs
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a, **k: True)
    b = _ns(suite="smoke,identity,speed,conc")
    cli._prefill_proxy_gate(b)
    assert not getattr(b, "skip_stages", ()) or "speed" not in b.skip_stages


def test_a_named_gpu_session_gets_the_owners_label_prefix():
    from yunshu_verify import queue

    assert (
        queue.session_label("verify2-nightly", "m1", "run-abc") == "verify2-nightly-m1"
    )
    assert queue.session_label(None, "m1", "20261122-1-x" * 4).startswith("verify-m1-")


def test_an_identical_base_and_candidate_commit_skips_the_gate(monkeypatch):
    """An A/A (same commit both arms) has nothing for refequiv to compare: it only queued a 27B job ahead of the A/A itself."""
    from types import SimpleNamespace

    cli, calls = _fake(monkeypatch, "refactor: split", [{"status": "PASS"}])
    monkeypatch.setattr(
        abrun, "resolve_arm", lambda *a, **k: SimpleNamespace(commit="c" * 40)
    )
    a = _ns()
    assert cli._refactor_gate(a) is None and calls == []
    assert a.suite == "smoke,identity,speed"


def test_the_proxy_gate_skips_an_aa_so_its_speed_stages_still_run(monkeypatch):
    """An A/A measures the tool: refequiv of one tree against itself is always identical and would drop the very stages the A/A is for."""
    from types import SimpleNamespace

    cli, calls = _fake(monkeypatch, "perf: touch up", [_res(), _res()])
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a, **k: False)
    monkeypatch.setattr(
        abrun, "resolve_arm", lambda *a, **k: SimpleNamespace(commit="c" * 40)
    )
    a = _ns(suite="smoke,identity,speed,conc")
    cli._prefill_proxy_gate(a)
    assert calls == [] and not getattr(a, "skip_stages", ())
    # the same commit with an environment difference is an experiment, not an A/A: its speed stages run too, and
    # no refequiv job is queued (only the environment differs; a dispatch-trace probe of the code has nothing to compare)
    b = _ns(suite="smoke,identity,speed,conc", cand_env=["A=1"])
    cli._prefill_proxy_gate(b)
    assert calls == [] and not getattr(b, "skip_stages", ())
    # different commits with the same tree behave the same
    monkeypatch.setattr(
        abrun,
        "resolve_arm",
        lambda role, *a, **k: SimpleNamespace(
            commit=("1" if role == "base" else "2") * 40
        ),
    )
    monkeypatch.setattr(abrun, "git", lambda *a, **k: "t" * 40)
    c = _ns(suite="smoke,identity,speed,conc", cand_env=["A=1"])
    cli._prefill_proxy_gate(c)
    assert calls == [] and not getattr(c, "skip_stages", ())


def test_both_refequiv_gates_inherit_the_ab_priority(monkeypatch):
    """2026-11-28: the gate hard-coded p2 and held the A/B behind p3-p6 work for 28 min to 4.8 h."""
    cli, calls = _fake(
        monkeypatch, "refactor: split", [{"status": "PASS", "speed_pairs": False}]
    )
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a, **k: False)
    cli._refactor_gate(_ns(priority=5))
    assert [c.priority for c in calls] == [5] and calls[0].gate
    calls.clear()
    cli._prefill_proxy_gate(_ns(priority=6, suite="smoke,speed"))
    assert all(c.priority == 6 for c in calls)


def test_waiting_for_a_job_reports_progress(monkeypatch):
    import subprocess

    from yunshu_verify import gpuq

    g = gpuq.Gpuq()
    states = iter(["pending", "pending", "running", "done"])
    monkeypatch.setattr(
        g, "resolve", lambda jid: gpuq.Job({"id": jid, "state": next(states)})
    )
    slices = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **k: slices.append(argv[argv.index("--max-seconds") + 1]),
    )
    seen = []
    assert g.wait("j1", progress=lambda j, w: seen.append(j.state)).state == "done"
    assert seen == ["pending", "pending", "running"] and slices == ["300"] * 3


ENG = ["python/yunshu_engine/round_driver/driver.py"]
DOC = ["docs/a.md", "tests/unit/test_x.py"]


def test_every_engine_commit_of_the_range_must_declare_lossless_and_no_overrides():
    yes = "kernels: fuse\n\nLossless: yes\n"
    assert rg.range_declares_lossless([(yes, ENG), ("refactor: x", ENG)]) == (
        True,
        "all 2 engine commit(s) declare lossless",
    )
    ok, why = rg.range_declares_lossless([(yes, ENG), ("perf: faster", ENG)])
    assert not ok and "1 of 2" in why and "perf: faster" in why
    assert not rg.range_declares_lossless(
        [(yes, ENG), ("refactor: x\n\nLossless: no", ENG)]
    )[0]
    assert not rg.declares_lossless("refactor: split\n\nLossless: no\n")
    assert not rg.range_declares_lossless([])[0]
    # docs / tests commits need no declaration; a range with no engine commit declares nothing
    assert rg.range_declares_lossless([(yes, ENG), ("docs: words", DOC)])[0]
    assert not rg.range_declares_lossless([("docs: words", DOC)])[0]


def test_range_commits_parses_messages_and_paths_and_skips_merges_through_git(
    monkeypatch,
):
    seen = []

    def git(*a, **k):
        seen.append(a)
        return "\x01a: one\n\nbody\n\x02\nx/y.py\nz.md\n\x01b: two\n\x02\nq.py\n"

    assert rg.range_commits("B", "C", git) == [
        ("a: one\n\nbody\n", ["x/y.py", "z.md"]),
        ("b: two\n", ["q.py"]),
    ]
    assert "--no-merges" in seen[0] and seen[0][-1] == "B..C"


def test_the_gate_reads_the_whole_range_not_only_the_tip(monkeypatch):
    """The tip said 'Lossless: yes' but an earlier engine commit of the branch did not: the candidate is not declared lossless."""
    cli, calls = _fake(monkeypatch, "x", [{"status": "PASS", "speed_pairs": False}])
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a, **k: False)
    eng = "python/yunshu_engine/round_driver/driver.py"
    log = lambda body: lambda *a, **k: body if a[0] == "log" else "t"  # noqa: E731
    monkeypatch.setattr(
        abrun,
        "git",
        log(f"\x01tip\n\nLossless: yes\n\x02\n{eng}\n\x01perf: faster\n\x02\n{eng}\n"),
    )
    a = _ns()
    assert (
        cli._refactor_gate(a) is None
        and calls == []
        and a.suite == "smoke,identity,speed"
    )
    monkeypatch.setattr(
        abrun,
        "git",
        log(
            f"\x01tip\n\nLossless: yes\n\x02\n{eng}\n\x01refactor: b\n\x02\n{eng}\n\x01docs: w\n\x02\ndocs/a.md\n"
        ),
    )
    assert cli._refactor_gate(_ns()) is None and len(calls) == 1


def test_commit_msg_check_requires_a_declaration_for_engine_commits_only():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "dev"))
    import commit_lossless_check as c

    engine = ["python/yunshu_engine/round_driver/driver.py", "tests/unit/test_x.py"]
    assert "does not say whether it is lossless" in c.missing_declaration(
        "round driver: faster", engine
    )
    assert (
        c.missing_declaration("round driver: faster\n\nLossless: no\n", engine) is None
    )
    assert c.missing_declaration("x\n\nLossless: yes\n", engine) is None
    assert c.missing_declaration("refactor: split", engine) is None
    assert (
        c.missing_declaration(
            "docs: words",
            ["docs/a.md", "tests/unit/t.py", "python/yunshu_verify/ab.py"],
        )
        is None
    )
    assert c.missing_declaration("x", []) is None
    assert c.missing_declaration("Merge main into line-x", engine) is None


def test_refequiv_timeout_is_learned_from_the_finished_gpuq_jobs(tmp_path):
    """2026-11-28: two FN refequiv jobs declared 42 min; 54 earlier jobs of that model took <= 10.1 min (27B up to 15.8: the probe's own
    wall_s, 4-5 min, is not the job's time)."""
    import json
    import time

    from yunshu_verify import cli_refequiv as cr

    jobs = tmp_path / "jobs"
    (jobs / "archive").mkdir(parents=True)
    stamp = time.strftime("%m%d")
    for i, minutes in enumerate((5, 5.5, 9, 10, 4.5)):
        j = {
            "label": f"verify2-refequiv-m-b{i}-c{i}",
            "state": "done",
            "rc": 0,
            "started": 1000.0,
            "ended": 1000.0 + minutes * 60,
        }
        (jobs / ("archive" if i % 2 else ".")).joinpath(
            f"{stamp}-0000{i}-x.json"
        ).write_text(json.dumps(j))
    other = {
        "label": "verify2-refequiv-other-a-b",
        "state": "done",
        "rc": 0,
        "started": 0,
        "ended": 6000,
    }
    failed = {
        "label": "verify2-refequiv-m-a-b",
        "state": "failed",
        "rc": 1,
        "started": 1,
        "ended": 6000,
    }
    (jobs / f"{stamp}-1-o.json").write_text(json.dumps(other))
    (jobs / f"{stamp}-2-f.json").write_text(json.dumps(failed))
    # 10 x 1.5 + 3
    assert (
        cr.learned_timeout_min("m", 42, jobs)[0] == 18
        and "p95 10.0 min of 5" in cr.learned_timeout_min("m", 42, jobs)[1]
    )
    # never above the declared value
    assert cr.learned_timeout_min("m", 12, jobs)[0] == 12
    # no history: the declared value
    assert cr.learned_timeout_min("nobody", 42, jobs)[0] == 42


def test_embedded_kernel_body_changes_keep_same_trace_wall_pairs():
    for path in (
        "python/yunshu_engine/arch/qwen4/kernels/qsa_sparse_prefill.py",
        "python/yunshu_engine/blocks/attn_chain.py",
    ):
        differs = rg.runtime_may_differ("base", "cand", lambda *_: [path])
        assert differs, path
        results = [{**_res(), "prefill_nth": 2}]
        assert not rg.equivalent_everywhere(results, differs)
        assert rg.prefill_skips(
            ["speed", "speed_ttft_long"], results, runtime_differs=differs
        )[:2] == ([], [])


def test_proxy_continues_full_pairs_and_records_inconclusive(monkeypatch):
    cli, _ = _fake(
        monkeypatch,
        "perf: touch up",
        [{**_res(status="INCONCLUSIVE"), "prefill_nth": 2}],
        rc=2,
    )
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a: False)
    a = _ns()
    cli._prefill_proxy_gate(a)
    assert not getattr(a, "skip_stages", ())
    assert not getattr(a, "skip_ttft_prefill", ())
    assert a.proxy_refequiv["exit_code"] == 2
    assert a.proxy_refequiv["results"][0]["status"] == "INCONCLUSIVE"


def test_forced_refactor_cannot_skip_pairs_after_embedded_body_change(monkeypatch):
    cli, _ = _fake(monkeypatch, "refactor: kernel body", [_res(), _res()])
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a: True)
    a = _ns(refactor=True)
    assert cli._refactor_gate(a) is None
    assert a.suite == "smoke,identity,speed"
