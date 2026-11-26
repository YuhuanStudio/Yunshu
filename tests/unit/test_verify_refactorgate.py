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


def test_a_requested_speed_suite_is_not_replaced_by_refequiv_when_the_runtime_may_differ(monkeypatch):
    """11-26: base and cand many commits / an MLX version apart: refequiv said 'different' and the speed cells never ran."""
    cli, calls = _fake(monkeypatch, "refactor: split", [{"status": "FAIL"}], rc=1)
    monkeypatch.setattr(rg, "runtime_may_differ", lambda *a, **k: True)
    a = _ns()
    assert cli._refactor_gate(a) is None and calls == [] and a.suite == "smoke,identity,speed"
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
