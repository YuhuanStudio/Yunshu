"""Run-owned source trees are isolated, reproducible, and cleaned up."""

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.support.harness_path import use_harness

use_harness()
import fullcmp_checkout as fc  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def head():
    return subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()


def test_unknown_commit_before_creating_output(tmp_path):
    with pytest.raises(fc.UnknownCommitError, match="Unknown commit"):
        fc.resolve_commit(REPO, "no-such-commit-111")
    assert not list(tmp_path.iterdir())


def test_checkout_reuses_and_recreates_removed_tree(tmp_path):
    with fc.Checkouts(REPO, tmp_path) as trees:
        first = trees.checkout(head())
        assert trees.checkout(head()) == first
        shutil.rmtree(first)
        assert trees.checkout(head()) == first
        assert (first / "python").is_dir()
        subprocess.run(
            ["git", "-C", str(REPO), "worktree", "remove", "--force", str(first)],
            check=True,
        )
        assert trees.checkout(head()) == first
        assert (first / "python").is_dir()
    assert not first.exists()


def test_checkout_removed_after_error(tmp_path):
    with pytest.raises(RuntimeError):
        with fc.Checkouts(REPO, tmp_path) as trees:
            tree = trees.checkout(head())
            raise RuntimeError("injected")
    assert not tree.exists()


def test_checkout_removed_on_sigterm(tmp_path):
    import signal

    with pytest.raises(SystemExit) as exc:
        with fc.Checkouts(REPO, tmp_path) as trees:
            tree = trees.checkout(head())
            signal.raise_signal(signal.SIGTERM)
    assert exc.value.code == 128 + signal.SIGTERM
    assert not tree.exists()


def test_audit_unknown_commit_is_rejected_before_reading_inputs(
    tmp_path, monkeypatch, capsys
):
    import json

    import fullcmp_audit_manifest as audit

    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps({"sha": "no-commit-for-audit-111"}))
    monkeypatch.setattr(audit.frun, "PIN_PATH", pin)
    monkeypatch.setattr(audit, "RUN_DIR", tmp_path / "missing")
    output = tmp_path / "no-output" / "audit.json"
    assert audit.main(["--out", str(output)]) == 2
    assert capsys.readouterr().err.strip() == "Unknown commit: no-commit-for-audit-111"
    assert not output.parent.exists()


def test_simultaneous_runs_have_distinct_checkouts(tmp_path):
    with fc.Checkouts(REPO, tmp_path) as first, fc.Checkouts(REPO, tmp_path) as second:
        a = first.checkout(head())
        b = second.checkout(head())
        assert a != b and a.is_dir() and b.is_dir()
    assert not a.exists() and not b.exists()
