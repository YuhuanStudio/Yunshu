"""m3run's cross-worktree byte-code cache: the pyc header (mtime, size) must come out the same in two checkouts of the same content."""

import os
import subprocess
import sys
from pathlib import Path

DEV = Path(__file__).resolve().parents[2] / "scripts/dev"
sys.path.insert(0, str(DEV))

import m3run_pyc as pyc  # noqa: E402


def _repo(path: Path, body: str) -> Path:
    path.mkdir(parents=True)
    (path / "tests").mkdir()
    (path / "tests/test_a.py").write_text(body)
    (path / "notes.py").write_text("x = 1\n")
    for cmd in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"],
    ):
        subprocess.run(["git", *cmd], cwd=path, check=True)
    return path


def test_same_content_in_two_checkouts_gets_the_same_mtime_and_a_changed_file_does_not(
    tmp_path,
):
    a, b = (
        _repo(tmp_path / "a", "def test():\n    assert 1\n"),
        _repo(tmp_path / "b", "def test():\n    assert 1\n"),
    )
    c = _repo(tmp_path / "c", "def test():\n    assert 2\n")
    os.utime(b / "tests/test_a.py", (5, 5))
    # notes.py is outside the pinned roots
    assert [pyc.pin_mtimes(x) for x in (a, b, c)] == [1, 1, 1]
    m = [int((x / "tests/test_a.py").stat().st_mtime) for x in (a, b, c)]
    assert m[0] == m[1] != m[2]


def test_save_then_prep_restores_pycache_into_a_new_checkout(tmp_path, monkeypatch):
    a = _repo(tmp_path / "a", "def test():\n    assert 1\n")
    (a / "tests/__pycache__").mkdir()
    (a / "tests/__pycache__/test_a.pytest-1.pyc").write_bytes(b"rewritten")
    (a / "notes.pyc").write_bytes(b"outside the roots")
    seed = tmp_path / "seed"
    monkeypatch.chdir(a)
    assert pyc.main(["m3run_pyc", "save", str(seed)]) == 0
    assert not (seed / "notes.pyc").exists()
    b = _repo(tmp_path / "b", "def test():\n    assert 1\n")
    monkeypatch.chdir(b)
    assert pyc.main(["m3run_pyc", "prep", str(seed)]) == 0
    assert (b / "tests/__pycache__/test_a.pytest-1.pyc").read_bytes() == b"rewritten"


def test_prep_prunes_byte_code_of_a_package_the_checkout_no_longer_has(tmp_path):
    top = tmp_path / "wt"
    (top / "python/pkg/live/__pycache__").mkdir(parents=True)
    (top / "python/pkg/live/mod.py").write_text("x = 1\n")
    (top / "python/pkg/live/__pycache__/mod.cpython-313.pyc").write_bytes(b"pyc")
    # a deleted package: only its byte-code tree, restored from the seed, is left
    (top / "python/pkg/gone/__pycache__").mkdir(parents=True)
    (top / "python/pkg/gone/__pycache__/__init__.cpython-313.pyc").write_bytes(b"pyc")
    seed = tmp_path / "seed"
    (seed / "python/pkg/gone/__pycache__").mkdir(parents=True)
    (seed / "python/pkg/gone/__pycache__/__init__.cpython-313.pyc").write_bytes(b"pyc")
    assert pyc.prune_orphans(seed, top) == 1
    assert not (top / "python/pkg/gone").exists()
    assert not (seed / "python/pkg/gone").exists()
    assert (top / "python/pkg/live/__pycache__/mod.cpython-313.pyc").exists()
