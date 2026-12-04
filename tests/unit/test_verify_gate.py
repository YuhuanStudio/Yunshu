"""yunshu-verify gate: the pure judges (fail closed), the long-suite reference, the evidence fingerprint and the job port.

Ported from the deleted test_yv_verify.py gate groups (judge_rows, judge_long, long_base) and test_yv_free_port.py. The gate's
own run (resume, install marker, reuse) needs a fake queue and a gate script; those paths are covered by test_verify_ab.py.
The server_path judge is a release-gate script (scripts/release/check_server_path.py), which survives the yv deletion.
"""

from __future__ import annotations

import importlib.util
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import gate  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "f.txt").write_text("one\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "one")
    return repo


def _commit(repo: Path, text: str) -> None:
    (repo / "f.txt").write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", text)


# -- stage rows -------------------------------------------------------------------------------------------------------------
def test_judge_rows():
    ok, why = gate.judge_rows(
        [
            {"check": "install.build", "status": "PASS"},
            {"check": "install.x", "status": "SKIP", "optional": True},
        ],
        "install.",
    )
    assert ok and not why
    ok, why = gate.judge_rows(
        [
            {"check": "install.build", "status": "PASS"},
            {"check": "families.gemma", "status": "SKIP"},
        ],
        "",
    )
    assert not ok and "families.gemma" in why[0]
    ok, _ = gate.judge_rows(
        [{"check": "serve-27b.server_path", "status": "CONTENDED", "detail": "x"}],
        "serve-27b.",
    )
    assert not ok
    assert not gate.judge_rows([], "soak.")[0]  # no rows: the stage did not finish
    assert not gate.judge_rows([{"check": "soak.boot", "status": "SKIP"}], "soak.")[0]
    # a stage judges only its own rows
    ok, _ = gate.judge_rows(
        [
            {"check": "soak.mmlu", "status": "PASS"},
            {"check": "soak.realistic", "status": "FAIL"},
        ],
        "soak.mmlu",
    )
    assert ok


# -- long suite -------------------------------------------------------------------------------------------------------------
def test_judge_long_fails_closed():
    stg = ["identity", "longqa"]
    good = {
        "overall": "PASS",
        "exit_code": 0,
        "stages": [{"name": n, "status": "PASS"} for n in stg],
    }
    assert gate.judge_long(good, stg)[0]
    assert not gate.judge_long(None, stg)[0]
    missing = dict(good, stages=good["stages"][:1])
    assert not gate.judge_long(missing, stg)[0]
    notrun = dict(
        good, stages=[good["stages"][0], {"name": "longqa", "status": "NOT_RUN"}]
    )
    assert not gate.judge_long(notrun, stg)[0]
    assert not gate.judge_long(dict(good, overall="INCOMPLETE", exit_code=2), stg)[0]
    assert not gate.judge_long(dict(good, exit_code=1), stg)[0]


def test_long_base_is_the_newest_release_tag_before_head(tmp_path):
    repo = _repo(tmp_path)
    assert gate.long_base(repo) == "origin/main"  # no tag reachable
    _git(repo, "tag", "v0.0.1")
    _commit(repo, "two\n")
    assert gate.long_base(repo) == "v0.0.1"
    _git(repo, "tag", "v0.0.2")  # HEAD is the release under test: the tag before it
    assert gate.long_base(repo) == "v0.0.1"


# -- evidence fingerprint ---------------------------------------------------------------------------------------------------
def test_stage_fingerprint_reruns_on_any_change_and_reuses_the_same_tree(tmp_path):
    repo = _repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD")
    base = gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo)
    assert gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo) == base
    assert gate.stage_fingerprint("install", {"AGENT_TURNS": "9"}, head, repo) != base
    assert gate.stage_fingerprint("serve-27b", {"AGENT_TURNS": "4"}, head, repo) != base
    (repo / "f.txt").write_text("uncommitted\n")  # an uncommitted edit reruns
    edited = gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo)
    assert edited != base
    assert gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo) == edited
    _git(repo, "checkout", "--", "f.txt")
    assert gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo) == base


# -- job ports --------------------------------------------------------------------------------------------------------------
def test_gate_job_port_is_free_at_submit_time():
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    held.listen(1)
    port = held.getsockname()[1]
    try:
        with pytest.raises(RuntimeError):
            gate._free_port(first=port, last=port)
    finally:
        held.close()


def test_no_fixed_gate_port_left():
    assert not hasattr(gate, "GATE_PORT")


# -- server_path judge (release gate script, not yv) ------------------------------------------------------------------------
def _load_server_path():
    spec = importlib.util.spec_from_file_location(
        "check_server_path", ROOT / "scripts/release/check_server_path.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_server_path_judge_noise_vs_real_gap():
    m = _load_server_path()
    # one noisy case at 0.947 (a former flake) with a mean of 1.0 passes
    assert m.judge([0.987, 1.0, 0.995, 0.947], True, True, 0.90, 0.965) == "PASS"
    # a real 5% serving overhead on every case fails on the geometric mean
    assert m.judge([0.95, 0.95, 0.95, 0.95], True, True, 0.90, 0.965) == "FAIL"
    # one gross regression fails on the floor
    assert m.judge([1.0, 1.0, 1.0, 0.85], True, True, 0.90, 0.965) == "FAIL"
    assert (
        m.judge([1.0], False, True, 0.90, 0.965) == "FAIL"
    )  # text mismatch always fails
    assert (
        m.judge([1.0], True, False, 0.90, 0.965) == "FAIL"
    )  # spec mismatch always fails
    assert m.judge([], True, True, 0.90, 0.965) == "ERROR"


def test_gate_install_root_is_external_and_infra_is_exit_2(monkeypatch, capsys):
    import types

    from yunshu_verify import cli, gate
    from yunshu_verify.gpuq import InfraError

    assert not str(gate.default_root().parent / "gate-root").startswith(
        str(__import__("pathlib").Path.home())
    )
    monkeypatch.setattr(
        gate,
        "run_gate",
        lambda *a, **k: (_ for _ in ()).throw(InfraError("queue down")),
    )
    ns = types.SimpleNamespace(
        stages="install",
        fresh=False,
        priority=0,
        ref=None,
        label_prefix=None,
        root=None,
        cell_timeout_min=None,
    )
    assert (
        cli.cmd_gate(ns) == 2 and "infra error: queue down" in capsys.readouterr().out
    )
