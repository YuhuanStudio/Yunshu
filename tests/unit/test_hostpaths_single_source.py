"""scripts/dev and scripts/release name no machine path (volume, home, helper address): the one place is
python/yunshu_verify/paths.py (python scripts import it, shell scripts eval its --sh output)."""

from __future__ import annotations

import contextlib
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LITERAL = re.compile(r"/Users/[a-z]|/Volumes/|192\.168\.")


def _scripts():
    for d in ("scripts/dev", "scripts/release"):
        for p in sorted((REPO / d).rglob("*")):
            if (
                p.is_file()
                and p.suffix not in {".pyc", ".json"}
                and "__pycache__" not in p.parts
            ):
                yield p


def test_no_machine_path_literals_in_dev_and_release_scripts():
    bad = []
    for p in _scripts():
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if LITERAL.search(line):
                bad.append(f"{p.relative_to(REPO)}:{n}: {line.strip()[:100]}")
    assert not bad, "machine path outside python/yunshu_verify/paths.py:\n" + "\n".join(
        bad
    )


def test_paths_sh_exports_every_value_shell_scripts_read():
    out = subprocess.run(
        [sys.executable, str(REPO / "python/yunshu_verify/paths.py"), "--sh"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    exported = set(re.findall(r"^export (\w+)=", out, re.M))
    used = set()
    for p in _scripts():
        if p.suffix == ".py":
            continue
        with contextlib.suppress(UnicodeDecodeError):
            used |= set(re.findall(r"\$\{?(YVP_\w+)", p.read_text()))
    assert used, "no shell script reads the paths.py exports any more"
    assert not used - exported, used - exported


def test_verify_package_names_no_machine_path_outside_paths_py():
    bad = []
    for p in sorted((REPO / "python/yunshu_verify").rglob("*")):
        if p.is_file() and p.suffix in {".py", ".toml"} and p.name != "paths.py":
            for n, line in enumerate(p.read_text().splitlines(), 1):
                if LITERAL.search(line):
                    bad.append(f"{p.relative_to(REPO)}:{n}")
    assert not bad, bad


def test_frontend_scripts_and_unit_conftest_name_no_machine_path():
    """MS-152: the frontend motion/brand helpers and the unit conftest take machine paths from env / paths.py."""
    bad = []
    for rel in (
        "frontend/scripts/motion/evidence.mjs",
        "frontend/browser/brand.spec.ts",
        "tests/unit/conftest.py",
    ):
        for n, line in enumerate((REPO / rel).read_text().splitlines(), 1):
            if LITERAL.search(line):
                bad.append(f"{rel}:{n}")
    assert not bad, bad
