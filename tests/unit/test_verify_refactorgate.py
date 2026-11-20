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

    from yunshu_verify import cli

    monkeypatch.setattr(
        cli.abrun, "resolve_arm", lambda *a, **k: SimpleNamespace(commit="c" * 40)
    )
    monkeypatch.setattr(cli.abrun, "git", lambda *a, **k: message)
    calls = []

    def fake(ns):
        calls.append(ns)
        ns.refequiv_results = results
        return rc

    monkeypatch.setattr(cli, "cmd_refequiv", fake)
    return cli, calls


def test_a_declared_refactor_runs_refequiv_first_and_skips_speed(monkeypatch):
    cli, calls = _fake(
        monkeypatch, "refactor: split", [{"status": "PASS", "speed_pairs": False}]
    )
    a = _ns()
    assert cli._refactor_gate(a) is None and len(calls) == 1
    assert a.suite == "smoke,identity"


def test_a_failed_refequiv_ends_the_run_and_an_ordinary_commit_skips_the_gate(
    monkeypatch,
):
    cli, calls = _fake(monkeypatch, "refactor: split", [{"status": "FAIL"}], rc=1)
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
