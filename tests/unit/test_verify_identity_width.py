"""The identity executor accepts 2 to 32 concurrent rows (the driver's row cap) and the tiny spec carries the wide cells."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify.executors import identity  # noqa: E402
from yunshu_verify.spec import Cell, load_cells  # noqa: E402


def _cells() -> dict[str, Cell]:
    return {c.id: c for c in load_cells()}


@pytest.mark.parametrize(
    ("cell_id", "n", "est_s", "max_tokens"),
    [
        ("tiny_solo_equals_concurrent_2", 2, 20, 32),
        ("tiny_solo_equals_concurrent_16", 16, 40, 32),
        ("tiny_solo_equals_concurrent_32", 32, 80, 24),
    ],
)
def test_wide_identity_cells_exist(cell_id, n, est_s, max_tokens):
    cell = _cells()[cell_id]
    assert cell.kind == "identity"
    assert cell.params["n"] == n
    assert cell.params["mode"] == "concurrent"
    assert cell.params["max_tokens"] == max_tokens
    assert cell.est_s == est_s
    assert cell.requires == ("tiny",)


@pytest.mark.parametrize(
    ("n", "ok"), [(1, False), (2, True), (16, True), (32, True), (33, False)]
)
def test_validate_row_width(n, ok):
    cell = dataclasses.replace(
        _cells()["tiny_solo_equals_concurrent_8"], params={"mode": "concurrent", "n": n}
    )
    problems = executors.lint(cell)
    assert (problems == []) is ok, problems
    if not ok:
        with pytest.raises(ValueError, match="between 2 and 32"):
            identity.validate(cell)


def test_no_problem_for_shipped_wide_cells():
    for cid in (
        "tiny_solo_equals_concurrent_2",
        "tiny_solo_equals_concurrent_16",
        "tiny_solo_equals_concurrent_32",
    ):
        assert executors.lint(_cells()[cid]) == []
