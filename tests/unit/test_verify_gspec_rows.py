"""MS-143: the spec-identity stage covers 2 to 32 concurrent rows (candidate with drafting == candidate with drafting off, per row)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import ab, executors  # noqa: E402
from yunshu_verify.executors import golden  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402


def _cells():
    return {c.id: c for c in load_cells()}


@pytest.mark.parametrize("n", [2, 8, 16, 32])
def test_row_cells_exist_and_are_in_the_spec_stage(n):
    cell = _cells()[f"ab_gspec_rows_{n}"]
    assert f"ab_gspec_rows_{n}" in ab.STAGES["gspec_identity"]["cells"]
    prompts = cell.params["prompt"]
    assert len(prompts) == n and cell.params["concurrent"] is True
    assert len({golden.text_of(p) for p in prompts}) == n, (
        "every row must be a different prompt"
    )
    assert executors.lint(cell) == []
    assert {"base", "cand", "candoff"} == set(ab.STAGES["gspec_identity"]["arms"])


def test_every_stage_cell_exists():
    cells = _cells()
    for stage, d in ab.STAGES.items():
        assert all(c in cells for c in d["cells"]), stage
