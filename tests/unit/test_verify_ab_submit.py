"""A rejected `yunshu-verify ab` submission fails at submit: non-zero exit, the error on stderr, no run directory and no process."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import cli  # noqa: E402


def args(tmp_path, **kw):
    d = dict(
        suite="speed",
        quick=False,
        detach=True,
        base="HEAD",
        cand="HEAD",
        model="qwen3.8-27b-oq4e-mtp",
        env=[],
        cand_env=[],
        base_env=[],
        results=str(tmp_path / "res"),
        label="t",
        raw_argv=[],
        no_snapshot=True,
        # a timing suite must name its path (engagement.py)
        engaged_na="these tests exercise other submit refusals",
    )
    d.update(kw)
    return types.SimpleNamespace(**d)


def refuse_spawn(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a rejected submission must not start a process")

    monkeypatch.setattr(subprocess, "Popen", boom)


def test_an_unknown_suite_or_stage_fails_at_submit_with_the_error_on_stderr(
    tmp_path, monkeypatch, capsys
):
    refuse_spawn(monkeypatch)
    rc = cli.cmd_ab(args(tmp_path, suite="nonesuch"))
    out = capsys.readouterr()
    assert (
        rc == 2
        and "nonesuch" in out.err
        and "not a suite or stage" in out.err
        and out.out == ""
    )
    assert not (tmp_path / "res").exists(), (
        "nothing that looks like a pending run is registered"
    )


def test_an_unknown_model_fails_at_submit(tmp_path, monkeypatch, capsys):
    refuse_spawn(monkeypatch)
    rc = cli.cmd_ab(args(tmp_path, model="no-such-model"))
    assert (
        rc == 2
        and "no-such-model" in capsys.readouterr().err
        and not (tmp_path / "res").exists()
    )


def test_a_malformed_env_pair_fails_at_submit(tmp_path, monkeypatch, capsys):
    refuse_spawn(monkeypatch)
    rc = cli.cmd_ab(args(tmp_path, env=["NOEQUALS"]))
    assert rc == 2 and capsys.readouterr().err and not (tmp_path / "res").exists()


def test_a_missing_suite_is_an_error_on_stderr(tmp_path, capsys):
    rc = cli.cmd_ab(args(tmp_path, suite=None, detach=False))
    assert rc == 2 and "--suite or --quick is required" in capsys.readouterr().err


def _repo(tmp_path):
    import subprocess

    d = tmp_path / "wt"
    d.mkdir()
    g = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*g, "init", "-q"], cwd=d, check=True)
    (d / "a.txt").write_text("1")
    subprocess.run([*g, "add", "."], cwd=d, check=True)
    subprocess.run([*g, "commit", "-qm", "c"], cwd=d, check=True)
    return d


def test_gate_candidate_checkout_is_pinned_and_dirty_is_refused(tmp_path):
    """A gate's cand must be a pinned snapshot (PM-SNAPSHOT-RULE): a clean checkout becomes a worktree of its commit, a dirty one is refused."""
    from yunshu_verify import abrun

    d = _repo(tmp_path)
    plain = abrun.resolve_arm("cand", str(d), tmp_path / "trees")
    assert plain.path == d.resolve(), "dev runs keep using the live checkout"
    pinned = abrun.resolve_arm("cand", str(d), tmp_path / "trees", pin=True)
    assert (
        pinned.path != d.resolve()
        and pinned.path.parent == tmp_path / "trees"
        and pinned.commit == plain.commit
    )
    (d / "a.txt").write_text("2")
    assert abrun.resolve_arm("cand", str(d), tmp_path / "trees").dirty
    with pytest.raises(abrun.InfraError, match="pinned snapshot"):
        abrun.resolve_arm("cand", str(d), tmp_path / "trees", pin=True)
    assert "full" in abrun.GATE_SUITES and "quick" not in abrun.GATE_SUITES


def test_an_underpowered_decode_only_env_ab_is_refused_at_submit_not_after_the_proxy(
    tmp_path, monkeypatch, capsys
):
    """ms180 block 3 / 4 vs 2 (same commit, YUNSHU_MTP_BLOCK_SIZE differs): six detached runs ended with only ab.log, refused by M30 inside the child
    after a refequiv probe had spent GPU time. The refusal is decided from recorded history, so it happens at submit (stderr, no run dir, no process);
    the TTFT cells the proxy would drop do not count against the run."""
    from yunshu_verify import abrun, scoreboard, session

    arm = types.SimpleNamespace(commit="a" * 40, path=tmp_path)
    monkeypatch.setattr(abrun, "resolve_arm", lambda name, spec: arm)
    monkeypatch.setattr(abrun, "check_base_ancestor", lambda base, cand: None)
    refuse_spawn(monkeypatch)
    monkeypatch.setattr(session, "catalog_entry", lambda m: {"id": "m"})
    monkeypatch.setattr(scoreboard, "load_runs", lambda *_: [])
    monkeypatch.setattr(
        scoreboard,
        "cell_mde_history",
        lambda runs, mid: {
            "decode:prose": [2.2, 2.3, 2.2],
            "ttft_warm@1k": [5.0, 6.0, 7.0],
        },
    )
    a = args(
        tmp_path,
        cand_env=["YUNSHU_MTP_BLOCK_SIZE=3"],
        speed_tol=None,
        ctx=None,
        drop_underpowered=False,
        allow_underpowered=False,
        base_not_ancestor_ok=True,
        skip_ttft_prefill=(),
    )
    rc = cli.cmd_ab(a)
    err = capsys.readouterr().err
    assert rc == 2 and "REFUSED" in err and "decode:prose" in err
    assert "ttft_warm" not in err, "the cell the proxy drops is not named"
    assert not (tmp_path / "res").exists()


def test_labels_sharing_thirty_characters_get_distinct_gpuq_labels():
    from yunshu_verify.abplan import job_label

    head = "keeper-aa-speed_ttft_long-qwen3.8-"
    a, b = (
        job_label(head + "27b-oq4e-mtp", "a0"),
        job_label(head + "flash-next-oq2.5e", "a0"),
    )
    assert a != b and a.endswith("-a0") and a.startswith("ab-keeper-aa-speed_ttft_-")
    assert job_label("short-label", "a0") == "ab-short-label-a0"
    # stable: a resubmission still finds its own job
    assert job_label(head + "27b-oq4e-mtp", "a0") == a
