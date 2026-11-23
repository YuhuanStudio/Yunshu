"""PM-SNAPSHOT-RULE guards: refequiv runs the tool from the pinned snapshot, and only gate suites pin their candidate."""

from __future__ import annotations

import inspect
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import ab, abrun, cli  # noqa: E402


def _repo(tmp_path):
    d = tmp_path / "wt"
    d.mkdir()
    g = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*g, "init", "-q"], cwd=d, check=True)
    (d / "a.txt").write_text("1")
    subprocess.run([*g, "add", "."], cwd=d, check=True)
    subprocess.run([*g, "commit", "-qm", "c"], cwd=d, check=True)
    return d


def test_refequiv_submits_from_the_snapshot_tree_only():
    src = inspect.getsource(cli.cmd_refequiv)
    assert "PYTHONPATH={tool_tree}/python" in src
    assert "REPO_ROOT" not in src


def test_gate_suites_are_exactly_the_merge_gating_ones():
    assert set(abrun.GATE_SUITES) == {"full", "long-gate", "long"}
    others = set(ab.SUITES) - set(abrun.GATE_SUITES)
    assert others and not others & {"full", "long-gate", "long"}


def test_gate_candidate_resolves_under_the_trees_dir(tmp_path):
    d = _repo(tmp_path)
    trees = tmp_path / "trees"
    arm = abrun.resolve_arm("cand", str(d), trees, pin=True)
    assert trees.resolve() in arm.path.resolve().parents
