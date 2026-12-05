"""MS-153: every unit test is in exactly one tier (cpu / mlx / e2e / gpu); no test is lost to the split and the rule agrees with reality."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tests.support import tiers  # noqa: E402


def _collected(*args: str) -> int:
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            *args,
        ],
        capture_output=True,
        text=True,
        cwd=REPO,
    ).stdout
    return sum(1 for ln in out.splitlines() if "::" in ln)


def test_every_unit_test_file_has_exactly_one_known_tier():
    files = sorted((REPO / "tests/unit").glob("test_*.py"))
    assert len(files) > 1000
    assert {tiers.tier_of(str(f)) for f in files} <= set(tiers.TIERS)


def test_tier_rule_precedence(tmp_path):
    cases = {
        "test_a.py": ("import json\n", "cpu"),
        "test_b.py": ("def test():\n    import mlx.core\n", "mlx"),
        "test_c.py": ("import mlx.core\nfrom httpx import ASGITransport\n", "e2e"),
        "test_d.py": ("import pytest\n@pytest.mark.gpu\ndef test(): ...\n", "gpu"),
        "test_e.py": ("import pytest\nmlx = pytest.importorskip('mlx.core')\n", "mlx"),
        "test_f_e2e.py": ("import json\n", "e2e"),
    }
    for name, (body, want) in cases.items():
        f = tmp_path / name
        f.write_text(body)
        assert tiers.tier_of(str(f)) == want, name


def test_the_tier_markers_partition_a_sample_of_the_collected_tests():
    """Per tier, `-m tier` collects exactly the tests of that tier's files, and the tiers add up to the whole selection (nothing lost, nothing twice)."""
    # two files per tier: the check is the partition arithmetic, and every collect subprocess imports its files (47 s with 30 files on the loaded helper)
    by: dict[str, list[str]] = {}
    for f in sorted((REPO / "tests/unit").glob("test_*.py")):
        files_of_tier = by.setdefault(tiers.tier_of(str(f)), [])
        if len(files_of_tier) < 2:
            files_of_tier.append(str(f))
    files = [f for fs in by.values() for f in fs]
    total = _collected(*map(str, files))
    parts = sum(_collected("-m", tier, *by[tier]) for tier in by)
    assert total > 0 and parts == total
    for tier in by:
        others = [f for t, fs in by.items() if t != tier for f in fs]
        if others:
            assert _collected("-m", tier, *others) == 0, tier


def test_ci_runs_every_hosted_tier_as_its_own_job():
    """MS-153: the CI unit job is a matrix over the tiers (gpu needs real models and runs through gpuq), selected by the tier marker."""
    text = (REPO / ".github/workflows/ci.yml").read_text()
    assert "tier: [cpu, mlx, e2e]" in text
    assert (
        '-m "${{ matrix.tier }} and not serial"' in text
        and '-m "${{ matrix.tier }} and serial"' in text
    )
    assert set(tiers.TIERS) - {"gpu"} == {"cpu", "mlx", "e2e"}
