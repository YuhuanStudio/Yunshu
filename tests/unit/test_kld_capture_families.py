"""The prefill KLD capture hook must produce a window for every family the tiny census builds (T1): the Inkling-2 ab (inkling2-fullstack) ended kld_ref INFRA with "prose-8k-0: the capture
hook wrote no window" because the hook was bound to family-specific forwards. Each family's tiny checkpoint is served in its own process (CPU) with the capture hooks installed, one prompt is
prefilled, and the window file must exist with one top-k row per prompt position. Runs when named (an M3 job): ``scripts/dev/m3run -- python -m pytest tests/unit/test_kld_capture_families.py``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import tinyckpt  # noqa: E402



TIMEOUT_S = 600  # one tiny family on the CPU device


def families() -> list[str]:
    """The census families whose tiny checkpoint is built here; ``KLD_CAPTURE_FAMILIES=a,b`` narrows the walk (a debugging run)."""
    only = [x for x in os.environ.get("KLD_CAPTURE_FAMILIES", "").split(",") if x]
    out = []
    for name in only or tinyckpt.arch_names():
        try:
            tinyckpt.resolve(f"tiny://{name}")
        except FileNotFoundError:
            continue
        out.append(name)
    return out


def test_the_census_lists_the_inkling_family():
    assert "inkling2" in tinyckpt.arch_names()


@pytest.mark.skipif(
    not any("test_kld_capture_families" in arg for arg in sys.argv),
    reason="runs when named: m3run -- python -m pytest tests/unit/test_kld_capture_families.py",
)
@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_every_census_family_produces_a_prefill_capture_window():
    pytest.importorskip("mlx.core")
    found = families()
    assert found, "no tiny checkpoint is built here (python -m yunshu_verify.tinyckpt build ARCH)"
    bad = {}
    for name in found:
        p = subprocess.run(
            [sys.executable, "-m", "kldcap.family_probe", str(tinyckpt.resolve(f"tiny://{name}")), "--cpu"],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": f"{ROOT / 'python'}:{ROOT}:{ROOT / 'scripts'}"},
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
        )
        line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        try:
            got = json.loads(line)
        except ValueError:
            bad[name] = f"no result (rc {p.returncode}): {p.stderr[-400:]}"
            continue
        if not got["window"] or got["positions"] < got["prompt_tokens"] - 1:
            bad[name] = got
    assert not bad, bad
