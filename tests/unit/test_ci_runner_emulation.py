"""ci-local must see what the hosted runner sees: the pieces that emulate it are pure and checked here without a GPU."""

import subprocess
import sys
from pathlib import Path

from scripts.dev import ci_paravirtual

ROOT = Path(__file__).resolve().parents[2]


def test_runner_path_shim_preserves_descriptor_capabilities(tmp_path):
    # A fresh interpreter imports the shim BEFORE shutil, just like sitecustomize.
    code = """
import os
from scripts.dev.ci_path_shim import install
before = [os.stat in s for s in (os.supports_dir_fd, os.supports_fd, os.supports_follow_symlinks)]
install(('/denied',))
assert before == [os.stat in s for s in (os.supports_dir_fd, os.supports_fd, os.supports_follow_symlinks)]
import shutil
assert shutil.rmtree.avoids_symlink_attacks
root = os.open('.', os.O_RDONLY | os.O_DIRECTORY)
os.mkdir('tree', dir_fd=root)
shutil.rmtree('tree', dir_fd=root)
os.close(root)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
        check=True,
    )


def test_runner_device_info_is_a_small_paravirtual_machine():
    info = ci_paravirtual.runner_info(
        {"device_name": "Apple M5 Max", "architecture": "applegpu_g17s", "other": 1}
    )
    assert info["device_name"] == "Apple Paravirtual device"
    assert info["architecture"].startswith("air64_v")
    assert info["other"] == 1
    assert info["max_recommended_working_set_size"] < 8 << 30
    assert info["memory_size"] <= 8 << 30


def test_runner_environment_matches_actions():
    out = subprocess.run(
        [
            "sh",
            "-c",
            f". {ROOT}/scripts/dev/ci_runner_env.sh; ci_runner_env_args",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert {"CI=true", "GITHUB_ACTIONS=true"} <= set(out)
    for name in ("TERM", "COLUMNS", "NO_COLOR", "FORCE_COLOR"):
        assert name in out and out[out.index(name) - 1] == "-u"


def test_ci_local_checks_out_like_actions_and_sets_the_runner_environment():
    src = (ROOT / "scripts/dev/ci-local").read_text()
    assert "fetch -q --no-tags --depth=1" in src and "git clone" not in src
    assert "ci_runner_env.sh" in src and src.count("$RUNNER_ENV") == 2
    # env stops reading options at the first NAME=VALUE: the runner's variables follow the last -u of each env call
    for line in src.splitlines():
        if "$RUNNER_ENV" in line and "env " in line:
            assert line.index("-u VIRTUAL_ENV") < line.index("$RUNNER_ENV")
