"""Real Git commits: tool-only work shares captures; serving edits do not."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from yunshu_verify import quality, refcache
from yunshu_verify.abrun import Arm


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "test")
    git(tmp_path, "config", "user.email", "test@example.com")
    for name in (
        *refcache.CAPTURE_TREE_PATHS,
        "python/yunshu_verify/quality.py",
        "scripts/kldcap/qjudge.py",
    ):
        file = tmp_path / name if Path(name).suffix else tmp_path / name / "x.py"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("value = 1\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "source")
    monkeypatch.setattr(quality.refcache, "runtime_id", lambda _: "runtime")
    monkeypatch.setattr(quality.hermetic, "server_env", lambda _: {})
    return tmp_path


def keys(repo):
    arm = Arm(
        "base",
        "ref",
        git(repo, "rev-parse", "HEAD"),
        repo,
        "dirty" if git(repo, "status", "--porcelain") else "",
    )
    ctx = quality.Ctx(Path("/model"), "ident", "corpus", None, 1.0)
    return quality.ArmSpec("base", arm).key(ctx), quality.ref_dir(ctx, arm)


@pytest.mark.parametrize(
    "path", ["python/yunshu_verify/quality.py", "scripts/kldcap/qjudge.py"]
)
def test_judge_only_commit_and_dirty_judge_preserve_arm_and_reference_keys(repo, path):
    before = keys(repo)
    (repo / path).write_text("value = 2\n")
    assert keys(repo) == before
    git(repo, "add", path)
    git(repo, "commit", "-qm", "judge only")
    assert keys(repo) == before


@pytest.mark.parametrize("path", refcache.CAPTURE_TREE_PATHS)
def test_serving_source_or_dependency_edit_changes_capture_keys(repo, path):
    before = keys(repo)
    file = repo / path if Path(path).suffix else repo / path / "x.py"
    file.write_text("value = 2\n")
    assert keys(repo) != before
    git(repo, "add", str(file))
    git(repo, "commit", "-qm", "serving change")
    assert keys(repo) != before


def test_new_and_deleted_serving_files_change_the_identity(repo):
    before = keys(repo)
    extra = repo / "python/yunshu_engine/new.py"
    extra.write_text("new = 1\n")
    assert keys(repo) != before
    extra.unlink()
    assert keys(repo) == before
    (repo / "python/yunshu_engine/x.py").unlink()
    assert keys(repo) != before


def test_missing_tree_falls_back_to_arm_key_and_own_runtime_is_retained(repo):
    assert (
        quality.capture_source_key(
            SimpleNamespace(path=repo / "gone", key="unavailable")
        )
        == "unavailable"
    )
    arm = SimpleNamespace(path=repo, key="commit", runtime_fingerprint="binary-1")
    before = quality.capture_source_key(arm)
    arm.runtime_fingerprint = "binary-2"
    assert quality.capture_source_key(arm) != before
