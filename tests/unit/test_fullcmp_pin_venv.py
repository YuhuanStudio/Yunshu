"""scripts/dev/fullcmp_pin_venv.py: a pin whose venv, worktree or lock is not what it names is an error, never a skip."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "fullcmp_pin_venv_t", ROOT / "scripts/dev/fullcmp_pin_venv.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tree(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "uv.lock").write_text("lock")
    for a in (
        ["init", "-q"],
        ["add", "uv.lock"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", "-C", str(wt), *a], check=True)
    sha = subprocess.run(
        ["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    py = tmp_path / "venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("py")
    return {
        "sha": sha,
        "worktree": str(wt),
        "venv": str(tmp_path / "venv"),
        "python_executable": str(py),
        "python_digest_sha256": hashlib.sha256(b"py").hexdigest(),
        "uv_lock_sha256": hashlib.sha256(b"lock").hexdigest(),
    }


def test_a_matching_pin_checks_clean(tmp_path):
    assert _load().check(_tree(tmp_path)) == []


def test_every_mismatch_is_reported(tmp_path):
    m = _load()
    pin = _tree(tmp_path)
    assert m.check({**pin, "python_digest_sha256": "0" * 64})
    assert m.check({**pin, "sha": "1" * 40})
    assert m.check({**pin, "uv_lock_sha256": "2" * 64})
    Path(pin["python_executable"]).unlink()
    assert m.check(pin) == [f"venv python missing: {pin['python_executable']}"]


def test_build_refuses_a_tree_that_is_not_the_pinned_one(tmp_path):
    m = _load()
    pin = {**_tree(tmp_path), "uv_lock_sha256": "3" * 64}
    assert "refusing to build" in m.build(pin)[0]


def test_main_exit_codes(tmp_path, capsys):
    m = _load()
    pin = tmp_path / "pin.json"
    pin.write_text(json.dumps({**_tree(tmp_path), "sha": "4" * 40}))
    assert m.main(["check", str(pin)]) == 1
    assert m.main(["bogus"]) == 2
    assert sys.version  # keep the import used


def test_a_venv_whose_packages_changed_in_place_fails_the_check(tmp_path):
    import sys

    m = _load()
    pin = _tree(tmp_path)
    pin["python_executable"] = sys.executable
    pin["python_digest_sha256"] = hashlib.sha256(
        Path(sys.executable).read_bytes()
    ).hexdigest()
    pin["packages"] = {"pytest": "0.0.0-not-installed-version"}
    problems = m.check(pin)
    assert any("package pytest" in p for p in problems)
