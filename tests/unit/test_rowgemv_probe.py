"""The row-GEMV probe's Metal source is generated per row count and its shape gate matches the MLX gemv constraints."""

from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "rowgemv_probe",
    Path(__file__).resolve().parents[2] / "scripts/research/rowgemv_probe.py",
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_source_is_specialised_per_row_count():
    assert "constexpr int R = 8;" in probe.kernel_source(8)
    assert "constexpr int R = 1;" in probe.kernel_source(1)


def test_shape_gate():
    assert probe.supported(10240, 2560) and probe.supported(262144, 2560)
    assert not probe.supported(
        10240, 2500
    )  # K not a multiple of the 128-wide lane block
    assert not probe.supported(3, 2560)
