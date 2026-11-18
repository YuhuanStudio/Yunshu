"""Characterization: how the decode sets close and undo a verify window (``commit`` / ``abort``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine.arch.qwen4.flashnext import FlashNextBatch
from yunshu_engine.round_driver.batch import DecodeBatch
from yunshu_engine.round_driver.dense import DenseBatch
from yunshu_engine.round_driver.generic import GenericBatch

SETS = [DecodeBatch, DenseBatch, GenericBatch, FlashNextBatch]


def _spied(cls):
    """An instance of ``cls`` with its three window hooks replaced by a recorder (no model, no caches)."""
    calls: list = []
    obj = object.__new__(cls)
    obj._last = object()  # an open window (DecodeBatch and FlashNextBatch assert it)
    obj.rows = [SimpleNamespace(i=0), SimpleNamespace(i=1), SimpleNamespace(i=2)]
    obj.commit_window = lambda row, path: calls.append(("commit", row.i, list(path)))
    obj.abort_window = lambda row: calls.append(("abort", row.i))
    obj.end_window = lambda: calls.append(("end",))
    return obj, calls


@pytest.mark.parametrize("cls", SETS, ids=lambda c: c.__name__)
def test_commit_keeps_a_prefix_per_row_then_ends_the_window_once(cls) -> None:
    obj, calls = _spied(cls)
    obj.commit([1, 3, 2])
    assert calls == [
        ("commit", 0, [0]),
        ("commit", 1, [0, 1, 2]),
        ("commit", 2, [0, 1]),
        ("end",),
    ]


@pytest.mark.parametrize("cls", SETS, ids=lambda c: c.__name__)
def test_commit_needs_one_kept_length_per_row(cls) -> None:
    obj, calls = _spied(cls)
    with pytest.raises(ValueError):
        obj.commit([1, 2])
    assert ("end",) not in calls


@pytest.mark.parametrize("cls", SETS, ids=lambda c: c.__name__)
def test_abort_undoes_every_rows_window_in_row_order(cls) -> None:
    obj, calls = _spied(cls)
    obj.abort()
    assert calls == [("abort", 0), ("abort", 1), ("abort", 2)]
