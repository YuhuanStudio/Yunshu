"""The omlx_q4 GDN patch is a class-level patch of the shared Qwen3.5 GDN class: after it is installed the Qwen3.5 (27B)
path must give the logits it gave with the oMLX prework patch alone. Runs in a subprocess (the patches are process-global)."""

import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]
CKPT = Path("/Volumes/Micron/models/tiny/qwen35")
SCRIPT = harness_path("q4_patch_shared_class_probe.py")


def _metal() -> bool:
    try:
        import mlx.core as mx

        return mx.metal.is_available()
    except Exception:
        return False


@pytest.mark.m5_gpu
@pytest.mark.skipif(
    not (_metal() and CKPT.exists()),
    reason="needs Metal and the tiny qwen35 checkpoint",
)
def test_qwen35_logits_equal_with_and_without_the_q4_patch():
    env = {
        "PYTHONPATH": str(ROOT / "python"),
        "HOME": str(Path("/Volumes/P5Plus/yunshu-build/modv2e/home")),
    }
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(CKPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-500:] + proc.stderr[-800:]
    assert '"B_equals_C": true' in proc.stdout
