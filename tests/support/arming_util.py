"""Test helper: arm the lane kernels' process state for one test and restore it afterwards (monkeypatch)."""

from __future__ import annotations

import dataclasses

from yunshu_engine.kernels import arming


def arm(monkeypatch, **fields) -> None:
    """``arming.Arming`` fields (stock_rows, sum_policy, sum_reuse) for the duration of the test."""
    unknown = set(fields) - set(arming.FIELDS)
    assert not unknown, unknown
    monkeypatch.setattr(arming, "_state", dataclasses.replace(arming._state, **fields))
