from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "qwen4_dflash_diag",
    Path(__file__).parents[2] / "scripts/research/qwen4_dflash_diag.py",
)
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


def test_leading_matches():
    assert diag.leading_matches([1, 2, 3], [1, 2, 9]) == 2
    assert diag.leading_matches([5], [1]) == 0


def test_summarize_accept_length_and_depth():
    rows = [
        ([1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7]),
        ([9, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7]),
    ]
    s = diag.summarize(rows)
    assert s["accept_length"] == 1 + (7 + 0) / 2
    assert s["depth_accuracy"][0] == 0.5 and s["depth_accuracy"][1] == 1.0
