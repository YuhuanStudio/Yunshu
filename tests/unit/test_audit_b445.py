"""Forced-window planning and the copy proposal have side effects: one answer per row per round."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash  # noqa: E402


def test_each_is_asked_once_a_round():
    calls = {"forced": 0, "copy": 0}

    def forced(row, width):
        calls["forced"] += 1
        return []

    def propose(row):
        calls["copy"] += 1
        return [1, 2]

    lane = object.__new__(FlashNextDFlash)
    lane._asked = {}
    lane.copy_rows = SimpleNamespace(propose=propose)
    driver, row = SimpleNamespace(_forced_window=forced), SimpleNamespace(generated=0)
    for _ in range(2):
        assert lane._forced(driver, row) == [] and lane._copied(row) == [1, 2]
    assert calls == {"forced": 1, "copy": 1}
    row.generated += 1
    lane._forced(driver, row)
    lane._copied(row)
    assert calls == {"forced": 2, "copy": 2}
