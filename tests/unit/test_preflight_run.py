"""yunshu_verify.preflight.run end to end on a real two-commit git repo (no GPU).

The candidate adds a python/ module with no unit test: the run fails unless the module is allowlisted
with a reason, and a malformed allowlist fails closed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

sys.path.insert(0, str(REPO / "python"))

from yunshu_verify import preflight  # noqa: E402

ALLOW = "python/yunshu_verify/preflight_allowlist.txt"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    root = tmp_path / "repo"
    for pkg in ("yunshu_engine", "yunshu_gateway", "yunshu_kv"):
        d = root / "python" / pkg
        d.mkdir(parents=True)
        (d / "__init__.py").write_text("")
    (root / "tests" / "unit").mkdir(parents=True)
    (root / "python" / "yunshu_verify").mkdir(parents=True)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    base = _git(root, "rev-parse", "HEAD")
    (root / "python" / "yunshu_engine" / "orphan.py").write_text("Y = 2\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "cand")
    cand = _git(root, "rev-parse", "HEAD")
    return root, base, cand


def _allow(root: Path, text: str) -> None:
    (root / ALLOW).write_text(text)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "allowlist")


def test_unmapped_module_fails_the_run(tmp_path):
    root, base, cand = _repo(tmp_path)
    code, lines = preflight.run(base, cand, root)
    assert code == 1
    assert any("UNMAPPED: python/yunshu_engine/orphan.py" in line for line in lines)


def test_allowlisted_module_passes(tmp_path):
    root, base, cand = _repo(tmp_path)
    _allow(root, "python/yunshu_engine/orphan.py  # covered by the smoke stage\n")
    code, lines = preflight.run(base, cand, root)
    assert code == 0, lines
    assert not any("UNMAPPED" in line for line in lines)


def test_entry_without_reason_fails_closed(tmp_path):
    root, base, cand = _repo(tmp_path)
    _allow(root, "python/yunshu_engine/orphan.py\n")
    with pytest.raises(ValueError, match="needs a path and a"):
        preflight.run(base, cand, root)


@pytest.mark.parametrize("entry", ["# only a comment\n"])
def test_empty_allowlist_is_not_an_exemption(tmp_path, entry):
    root, base, cand = _repo(tmp_path)
    _allow(root, entry)
    code, _ = preflight.run(base, cand, root)
    assert code == 1
