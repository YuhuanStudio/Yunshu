"""The published metadata pins the tested MLX-stack libraries, and an install is compared with uv.lock."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/release"))

import release_metadata as rm  # noqa: E402

LOCK = (ROOT / "uv.lock").read_text()


def _requirements(text: str) -> list[str]:
    project = tomllib.loads(text)["project"]
    out = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        out += extra
    return out


def test_the_real_pyproject_gets_exact_pins_everywhere():
    text = (ROOT / "pyproject.toml").read_text()
    out = rm.pinned_pyproject(text, LOCK)
    lock = rm.lock_versions(LOCK)
    for name in rm.PINNED:
        found = [r for r in _requirements(out) if r.split("=")[0].split(">")[0] == name]
        assert found, name
        assert all(r.startswith(f"{name}=={lock[name]}") for r in found), found
    assert f"mlx=={lock['mlx']}" in _requirements(out)
    project = tomllib.loads(out)["project"]
    for extra, reqs in project["optional-dependencies"].items():
        if any(r.startswith("mlx-vlm==") for r in reqs):
            assert f"mlx-audio=={lock['mlx-audio']}" in reqs, extra


def test_verify_reports_every_difference_and_a_missing_package():
    lock = rm.lock_versions(LOCK)
    good = {n: lock[n] for n in rm.VERIFIED}
    assert rm.version_problems(good, LOCK) == []
    bad = dict(good, **{"mlx-vlm": "9.9.9", "mlx-audio": None})
    problems = rm.version_problems(bad, LOCK)
    assert len(problems) == 2
    assert any("installed 9.9.9" in p for p in problems)
    assert any("installed nothing" in p for p in problems)


def test_the_gate_installs_the_versions_the_published_package_pins():
    lock = rm.lock_versions(LOCK)
    want = {f"{n}=={lock[n]}" for n in rm.VERIFIED}
    assert set(rm.constraints(LOCK).split()) == want
    gate = (
        ROOT / "scripts/release/gate.sh"
    ).read_text()  # source-scan: shell stage, no shell run in unit tests
    assert "release_metadata.py constraints" in gate
    assert "--constraints $OUT/install-constraints.txt" in gate
