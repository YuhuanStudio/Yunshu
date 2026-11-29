"""The zero-adaptation census as a test: every architecture in ``tests/fixtures/zeroadapt_census_pass.txt`` passes every cell
(load, chat, stream, forced tool grammar, prefix-cache hit == cold, SSD validator, solo == concurrent, no 5xx) with no Yunshu family
entry. The full walk is one process per type and takes a while, so it runs when its file is named, as its own M3 run:
``scripts/dev/m3run -- python -m pytest tests/unit/test_zeroadapt_census.py``. The list guards stay in the parallel suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support import zeroadapt_census as census  # noqa: E402

PASSING = [
    line.strip()
    for line in (Path(__file__).resolve().parents[1] / "fixtures" / "zeroadapt_census_pass.txt").read_text().splitlines()
    if line.strip() and not line.startswith("#")
]


def test_the_passing_list_names_installed_architectures():
    assert set(PASSING) <= set(census.vlm_types())


def test_the_cells_are_the_documented_ones():
    assert census.CELLS == ("load", "chat", "stream", "tool", "apc", "validator", "concurrent", "no5xx")


@pytest.mark.skipif(
    not any("test_zeroadapt_census" in arg for arg in sys.argv),
    reason="runs when named: m3run -- python -m pytest tests/unit/test_zeroadapt_census.py",
)
@pytest.mark.slow
@pytest.mark.timeout(7200)
def test_every_listed_architecture_passes_every_cell_with_no_family_entry():
    failed = {}
    for model_type in PASSING:
        verdict = census.isolated(model_type)
        if verdict.get("status") != "pass":
            failed[model_type] = {
                "status": verdict.get("status"),
                "cells": {k: v for k, v in verdict.get("cells", {}).items() if v[0] == "fail"},
                "msg": verdict.get("msg"),
            }
    assert not failed, failed
