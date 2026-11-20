"""scripts/dev/pytest_failsave.py keeps a failed test's id and full report; CI and ci-local load it (A035: no failure record to chase)."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(tmp_path, with_dir=True):
    t = tmp_path / "test_x.py"
    t.write_text(
        "def test_ok():\n    pass\n\ndef test_bad():\n    print('captured line')\n    assert 1 == 2, 'boom'\n"
    )
    env = {
        "PYTHONPATH": str(ROOT),
        "PATH": "/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if with_dir:
        env["YUNSHU_FAIL_LOG_DIR"] = str(tmp_path / "fails")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "scripts.dev.pytest_failsave",
            str(t),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )


def test_a_failed_test_is_saved_with_its_id_traceback_and_output(tmp_path):
    r = run(tmp_path)
    assert r.returncode == 1
    files = list((tmp_path / "fails").glob("*.json"))
    assert len(files) == 1
    doc = json.loads(files[0].read_text())
    assert doc["nodeid"].endswith("test_x.py::test_bad") and doc["phase"] == "call"
    assert "boom" in doc["longrepr"] and any(
        "captured line" in c for _n, c in doc["sections"]
    )


def test_nothing_is_written_without_the_directory_variable(tmp_path):
    run(tmp_path, with_dir=False)
    assert not (tmp_path / "fails").exists()


def test_ci_loads_the_plugin_in_both_runners():
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    local = (ROOT / "scripts/dev/ci-local").read_text()
    assert (
        ci.count("scripts.dev.pytest_failsave") >= 2
        and "YUNSHU_FAIL_LOG_DIR" in ci
        and "test-failures" in ci
    )
    assert local.count("scripts.dev.pytest_failsave") >= 4 and "ci-failures" in local
