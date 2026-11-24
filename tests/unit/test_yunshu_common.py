"""yunshu_common: shared numeric helpers with no gateway / engine dependency."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from yunshu_common.stats import LOCAL_HOSTS, finite_number, percentile

ROOT = Path(__file__).resolve().parents[2]


def test_percentile_interpolates_and_handles_empty():
    assert percentile([], 0.5) is None
    assert percentile([5.0], 0.95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([4.0, 1.0], 1.0) == 4.0


def test_finite_number_rejects_bool_nan_inf_and_text():
    assert finite_number(3) == 3.0 and isinstance(finite_number(3), float)
    for bad in (True, False, float("nan"), float("inf"), "3", None, [1]):
        assert finite_number(bad) is None


def test_loopback_hosts():
    assert {"127.0.0.1", "localhost", "::1", "[::1]"} == set(LOCAL_HOSTS)


def test_importing_common_pulls_in_neither_the_gateway_nor_the_engine():
    code = (
        "import sys, yunshu_common.stats;"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('yunshu_gateway', 'yunshu_engine', 'mlx')];"
        "assert not bad, bad; print('ok')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(ROOT / "python"), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
