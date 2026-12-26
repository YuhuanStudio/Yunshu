"""Submission defects of ``yunshu-verify ab``: a suite mixing the spec stages with others (and --arith-change-ok adding kld_ref to a spec suite)
is split into two runs instead of dying inside ab.log; every run has resume.json before its first job; a rejected run ends in a REJECTED line;
ab-orphans lists a dead orchestrator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.support.verify_ab_support import repo  # noqa: F401,E402
from yunshu_verify import abrun, cli_ab  # noqa: E402


def ns(**kw):
    base = dict(suite="identity,gspec_speed", quick=False, label="x", detach=False)
    return argparse.Namespace(**{**base, **kw})


def test_mixed_spec_suite_is_split_in_two():
    assert cli_ab._spec_split(ns()) == (["identity"], ["gspec_speed"])
    assert cli_ab._spec_split(ns(suite="spec")) is None
    assert cli_ab._spec_split(ns(suite="identity,speed")) is None


def test_split_submits_label_and_label_spec(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli_ab, "cmd_ab", cli_ab.cmd_ab)
    real = cli_ab.cmd_ab

    def fake(a):
        if cli_ab._spec_split(a):
            return real(a)
        seen.append((a.label, a.suite, a.raw_argv))
        return 0

    monkeypatch.setattr(cli_ab, "cmd_ab", fake)
    a = ns(
        raw_argv=[
            "--suite",
            "identity,gspec_speed",
            "--label",
            "x",
            "--arith-change-ok",
            "--detach",
            "--quick",
        ]
    )
    assert real(a) == 0
    assert [s[:2] for s in seen] == [("x", "identity"), ("x-spec", "gspec_speed")]
    assert "--suite=gspec_speed" in seen[1][2] and "--label=x-spec" in seen[1][2]
    assert "--quick" not in seen[1][2] and "--arith-change-ok" in seen[1][2]
    out = capsys.readouterr().out
    assert "x (identity)" in out and "x-spec (gspec_speed)" in out


def test_split_returns_first_nonzero(monkeypatch):
    monkeypatch.setattr(cli_ab, "cmd_ab", lambda a: 0 if a.label == "x" else 2)
    assert cli_ab._submit_split(ns(raw_argv=[]), ["identity"], ["gspec_speed"]) == 2


def test_reject_ends_with_rejected_line_and_exit_2(capsys):
    assert abrun.reject("boom") == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert err[0] == "yunshu-verify ab: boom" and err[-1].startswith("REJECTED:")


def test_pin_args_handles_both_forms():
    assert abrun.pin_args(
        ["--base", "main", "--cand=b", "--x"], {"--base": "1", "--cand": "2"}
    ) == ["--base=1", "--cand=2", "--x"]


def test_never_queued_reads_rejected(tmp_path):
    (tmp_path / "ab.log").write_text(
        "noise\nREJECTED: nothing was submitted to gpuq (why)\n"
    )
    assert cli_ab.never_queued(tmp_path).startswith("REJECTED:")


def test_orphans_lists_dead_orchestrators(tmp_path, capsys):
    import os

    for name, pid, extra in (
        ("dead", 2**22 + 12345, {}),
        ("alive", os.getpid(), {}),
        ("done", 2**22 + 12346, {"status": "done"}),
    ):
        d = tmp_path / "ab" / name
        d.mkdir(parents=True)
        (d / "state.json").write_text(
            json.dumps(
                {"label": name, "pid": pid, "jobs": {"j": {"final": None}}, **extra}
            )
        )
    (tmp_path / "ab" / "dead" / "resume.json").write_text("[]")
    found = cli_ab.find_orphans(tmp_path)
    assert (
        [o["label"] for o in found] == ["dead"]
        and found[0]["pending"] == 1
        and found[0]["resume"]
    )
    assert (
        cli_ab.cmd_ab_orphans(argparse.Namespace(results=str(tmp_path), resume=None))
        == 1
    )
    assert "ORPHAN" in capsys.readouterr().out


def test_setup_writes_resume_json_first_and_spec_arith_is_valid(
    tmp_path, repo, monkeypatch
):
    from tests.support.verify_ab_support import BASE_SCRIPT, FakeGq, args

    monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
    a = args(
        tmp_path,
        repo,
        base=str(repo),
        suite="spec",
        model="llama-3.1-8b-instruct-4bit",
        arith_change_ok=True,
    )
    a.raw_argv = [
        "--suite",
        "spec",
        "--base",
        "main",
        "--cand",
        "main",
        "--arith-change-ok",
        "--detach",
    ]
    rn = abrun.Runner(
        a, gq=FakeGq(BASE_SCRIPT), log=lambda m: None, results=Path(a.results)
    )
    # before: "run alone; use --suite spec" because --arith-change-ok had added kld_ref
    assert rn.setup() is None
    assert rn.stages == ["gspec_identity", "gspec_speed"]
    argv = json.loads((rn.dir / "resume.json").read_text())
    assert (
        "--detach" not in argv
        and any(x.startswith("--base=") for x in argv)
        and not rn.jobs
    )
