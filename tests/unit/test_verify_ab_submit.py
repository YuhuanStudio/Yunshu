"""A rejected `yunshu-verify ab` submission fails at submit: non-zero exit, the error on stderr, no run directory and no process."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import cli  # noqa: E402


def args(tmp_path, **kw):
    d = dict(suite="speed", quick=False, detach=True, base="HEAD", cand="HEAD", model="qwen3.8-27b-oq4e-mtp", env=[], cand_env=[], base_env=[], results=str(tmp_path / "res"), label="t", raw_argv=[], no_snapshot=True)
    d.update(kw)
    return types.SimpleNamespace(**d)


def refuse_spawn(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a rejected submission must not start a process")

    monkeypatch.setattr(subprocess, "Popen", boom)


def test_an_unknown_suite_or_stage_fails_at_submit_with_the_error_on_stderr(tmp_path, monkeypatch, capsys):
    refuse_spawn(monkeypatch)
    rc = cli.cmd_ab(args(tmp_path, suite="nonesuch"))
    out = capsys.readouterr()
    assert rc == 2 and "nonesuch" in out.err and "not a suite or stage" in out.err and out.out == ""
    assert not (tmp_path / "res").exists(), "nothing that looks like a pending run is registered"


def test_an_unknown_model_fails_at_submit(tmp_path, monkeypatch, capsys):
    refuse_spawn(monkeypatch)
    rc = cli.cmd_ab(args(tmp_path, model="no-such-model"))
    assert rc == 2 and "no-such-model" in capsys.readouterr().err and not (tmp_path / "res").exists()


def test_a_malformed_env_pair_fails_at_submit(tmp_path, monkeypatch, capsys):
    refuse_spawn(monkeypatch)
    rc = cli.cmd_ab(args(tmp_path, env=["NOEQUALS"]))
    assert rc == 2 and capsys.readouterr().err and not (tmp_path / "res").exists()


def test_a_missing_suite_is_an_error_on_stderr(tmp_path, capsys):
    rc = cli.cmd_ab(args(tmp_path, suite=None, detach=False))
    assert rc == 2 and "--suite or --quick is required" in capsys.readouterr().err
