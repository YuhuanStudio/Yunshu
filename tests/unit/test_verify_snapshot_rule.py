"""PM-SNAPSHOT-RULE guards: refequiv runs the tool from the pinned snapshot, and only gate suites pin their candidate."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import ab, abrun  # noqa: E402


def _repo(tmp_path):
    d = tmp_path / "wt"
    d.mkdir()
    g = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*g, "init", "-q"], cwd=d, check=True)
    (d / "a.txt").write_text("1")
    subprocess.run([*g, "add", "."], cwd=d, check=True)
    subprocess.run([*g, "commit", "-qm", "c"], cwd=d, check=True)
    return d


def test_refequiv_submits_from_the_snapshot_tree_only(tmp_path, monkeypatch):
    import argparse
    import json

    from yunshu_verify import abrun, cli_refequiv, queue, session, target

    entry = {"id": "m", "devices": ["m5"], "dir": "x", "traits": [], "mem_gb": 46}
    (tmp_path / "models" / "x").mkdir(parents=True)
    monkeypatch.setattr(session, "catalog_entry", lambda m: entry)
    monkeypatch.setattr(session, "model_dirs", lambda e=None: [tmp_path / "models"])
    live = tmp_path / "live-worktree"
    snap = tmp_path / "snapshot"
    monkeypatch.setattr(queue, "TREE", str(snap))  # the frozen tool copy
    monkeypatch.setattr(
        abrun,
        "resolve_arm",
        lambda name, spec, pin=False, **kw: type(
            "A", (), {"commit": spec * 8, "path": live / name, "python": "py"}
        )(),
    )
    monkeypatch.setattr(abrun, "check_mlx_pins", lambda *arms: None)
    monkeypatch.setattr(target, "preflight_tree", lambda path, python: None)
    sub = {}

    class FakeQ:
        def submit(self, label, argv, **kw):
            sub["argv"] = argv
            Path(argv[argv.index("--out") + 1]).write_text(json.dumps([]))
            return "j1"

        def wait(self, jid, **kw):
            return type("J", (), {"state": "done", "rc": 0})()

        def log_tail(self, jid, n=12):
            return ""

    monkeypatch.setattr(cli_refequiv, "Gpuq", FakeQ)
    ns = argparse.Namespace(
        base="a", cand="b", model="m", mode=["mtp"], reps=8, steps=16, priority=2,
        models_dir=None, results=str(tmp_path),
    )  # fmt: skip
    cli_refequiv.cmd_refequiv(ns)
    argv = sub["argv"]
    assert argv[:2] == [
        "env",
        f"PYTHONPATH={snap}/python",
    ]  # the tool runs from the snapshot
    assert str(live) not in argv[1]  # never the live worktree's python/
    assert str(live / "base") in argv  # the arms under test are still the live trees


def test_gate_suites_are_exactly_the_merge_gating_ones():
    assert set(abrun.GATE_SUITES) == {"full", "long-gate", "long"}
    others = set(ab.SUITES) - set(abrun.GATE_SUITES)
    assert others and not others & {"full", "long-gate", "long"}


def test_gate_candidate_resolves_under_the_trees_dir(tmp_path):
    d = _repo(tmp_path)
    trees = tmp_path / "trees"
    arm = abrun.resolve_arm("cand", str(d), trees, pin=True)
    assert trees.resolve() in arm.path.resolve().parents
