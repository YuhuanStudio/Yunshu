"""MS-139: the A/B reference cache is keyed by the serving tree, not the commit (T0, real git repos)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import refcache  # noqa: E402


def git(repo, *a):
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
        check=True,
        capture_output=True,
    )


def make(tmp_path):
    for p in refcache.TREE_PATHS:
        f = tmp_path / p / "x.py" if "." not in Path(p).name else tmp_path / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("1")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "a")
    return tmp_path


def test_docs_only_commit_shares_the_tree_id_and_an_engine_change_does_not(tmp_path):
    repo = make(tmp_path)
    a = refcache.tree_id(repo)
    (repo / "docs").mkdir()
    (repo / "docs/n.md").write_text("x")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "docs")
    assert refcache.tree_id(repo) == a and a.startswith("tree:")
    (repo / "python/yunshu_engine/x.py").write_text("2")
    git(repo, "commit", "-qam", "engine")
    assert refcache.tree_id(repo) != a


def test_dirty_or_incomplete_trees_have_no_id(tmp_path):
    repo = make(tmp_path)
    (repo / "python/yunshu_kv/x.py").write_text("dirty")
    assert refcache.tree_id(repo) is None
    assert refcache.tree_id(tmp_path / "missing") is None
