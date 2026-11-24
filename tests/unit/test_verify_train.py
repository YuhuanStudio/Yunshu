"""Merge-train gating: one integration head, impact-selected gate models, bisect by prefix."""

import subprocess

from yunshu_verify import train


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)


def _repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "t@t")
    _git(r, "config", "user.name", "t")
    (r / "python/yunshu_engine").mkdir(parents=True)
    (r / "python/yunshu_engine/a.py").write_text("x = 1\n")
    (r / "docs").mkdir()
    (r / "docs/a.md").write_text("a\n")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "base")
    return r


def _branch(r, name, path, text):
    _git(r, "checkout", "-q", "-b", name, "main")
    (r / path).write_text(text)
    _git(r, "commit", "-qam", name)
    _git(r, "checkout", "-q", "main")


def test_train_merges_clean_branches_names_a_conflict_and_selects_gates(tmp_path):
    r = _repo(tmp_path)
    _branch(r, "docs1", "docs/a.md", "b\n")
    _branch(r, "eng1", "python/yunshu_engine/a.py", "x = 2\n")
    _branch(r, "eng2", "python/yunshu_engine/a.py", "x = 3\n")  # conflicts with eng1
    t = train.build(r, "main", ["docs1", "eng1", "eng2"], tmp_path / "wt")
    assert t.merged == ["docs1", "eng1"] and t.conflicted == ["eng2"]
    models, imp = train.gate_models(train.changed(r, "main", t.head))
    assert imp.everything and models == list(
        train.GATE_MODELS
    )  # an engine file: every gate model, one run for the whole train


def test_a_train_of_docs_and_tool_branches_loads_no_model(tmp_path):
    r = _repo(tmp_path)
    _branch(r, "docs1", "docs/a.md", "b\n")
    t = train.build(r, "main", ["docs1"], tmp_path / "wt")
    assert train.gate_models(train.changed(r, "main", t.head))[0] == []


def test_culprit_is_the_first_branch_whose_prefix_fails():
    names = list("abcdefgh")
    calls = []

    def passes(prefix):
        calls.append(len(prefix))
        return "e" not in prefix

    assert train.culprit(names, passes) == "e"
    assert len(calls) <= 5
    assert train.culprit(names, lambda p: True) is None
