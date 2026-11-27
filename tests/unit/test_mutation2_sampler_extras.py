"""Kill tests for yunshu_engine/sampler_extras.py. The module imports mlx.core at top level, so the tests
install a numpy-backed stand-in for mlx.core (fixture ``se``) and never import the real mlx."""

from __future__ import annotations

import importlib
import sys
import types

import numpy as np
import pytest


class _Arr:
    def __init__(self, data, dtype=None):
        self.data = list(data)
        self.dtype = dtype

    def astype(self, dtype):
        return _Arr(self.data, dtype)


class _Sel:
    def __init__(self, log, idx):
        self.log, self.idx = log, idx

    def subtract(self, vals):
        self.log.append((list(self.idx.data), list(vals.data)))
        return "subtracted"


class _At:
    def __init__(self, log):
        self.log = log

    def __getitem__(self, key):
        idx = key[-1] if isinstance(key, tuple) else key
        return _Sel(self.log, idx)


class FakeLogits:
    def __init__(self, shape):
        self.shape = shape
        self.dtype = "float32"
        self.log = []

    @property
    def at(self):
        return _At(self.log)


class FakeIdx:
    """Stands in for a DryIndex: penalties() returns a fixed dict."""

    def __init__(self, pen):
        self.pen = pen

    def penalties(self, *args, **kwargs):
        return dict(self.pen)


@pytest.fixture
def se(monkeypatch):
    core = types.ModuleType("mlx.core")
    core.array = lambda data, dtype=None: _Arr(data, dtype)
    core.int32 = "int32"
    core.uint32 = "uint32"
    core.float32 = "float32"
    pkg = types.ModuleType("mlx")
    pkg.core = core
    monkeypatch.setitem(sys.modules, "mlx", pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.delitem(sys.modules, "yunshu_engine.sampler_extras", raising=False)
    mod = importlib.import_module("yunshu_engine.sampler_extras")
    yield mod
    sys.modules.pop("yunshu_engine.sampler_extras", None)


def test_defaults_are_pinned(se):
    p = se.DryProcessor(1.0)
    assert p.allowed_length == 2
    assert p.base == 1.75
    assert p.breakers == ()
    assert p.last_n <= 0  # -1 (or 0): the whole context is the window


def test_sync_grows_one_token_in_place(se):
    p = se.DryProcessor(1.0)
    a = p._sync(np.array([7]))
    b = p._sync(np.array([7, 8]))
    assert b is a and b.ids == [7, 8]


def test_sync_same_length_keeps_index_and_growth_is_incremental(se):
    p = se.DryProcessor(1.0)
    a = p._sync(np.array([1, 2, 3]))
    assert p._sync(np.array([1, 2, 3])) is a
    b = p._sync(np.array([1, 2, 3, 4, 5]))
    assert b is a and b.ids == [1, 2, 3, 4, 5]


def test_sync_first_call_on_fresh_processor(se):
    p = se.DryProcessor(1.0)
    assert p._sync(np.array([1, 2])).ids == [1, 2]


def test_sync_after_empty_context_rebuilds(se):
    p = se.DryProcessor(1.0)
    p._sync(np.array([], dtype=np.int64))
    assert p._sync(np.array([1, 2, 3])).ids == [1, 2, 3]


def test_sync_different_context_is_reindexed(se):
    p = se.DryProcessor(1.0)
    p._sync(np.array([4, 5]))
    assert p._sync(np.array([9, 9, 9])).ids == [9, 9, 9]


def test_sync_mismatch_at_last_position_is_reindexed_not_extended(se):
    p = se.DryProcessor(1.0)
    p._sync(np.array([4, 5]))
    # tokens[have-2] == 5 matches but tokens[have-1] == 7 does not: a different context
    assert p._sync(np.array([5, 7, 8])).ids == [5, 7, 8]


def test_sync_growth_checks_last_indexed_token(se):
    p = se.DryProcessor(1.0)
    a = p._sync(np.array([4, 5]))
    b = p._sync(
        np.array([4, 5, 6])
    )  # ids[-1] == 5 == tokens[have-1]: a growth, not a rebuild
    assert b is a and b.ids == [4, 5, 6]


def test_call_applies_penalty_through_apply(se):
    p = se.DryProcessor(multiplier=1.0, base=2.0, allowed_length=1)
    logits = FakeLogits((10,))
    out = p(
        np.array([1, 0, 1]), logits
    )  # the repeat of 1 is followed by 0: penalty 1.0 on token 0
    assert logits.log == [([0], [1.0])]
    assert out == "subtracted"


def test_follow_context_on_fresh_processor(se):
    p = se.DryProcessor(1.0)
    logits = FakeLogits((1, 10))
    p.follow_context([1, 2], logits)
    assert p._index.ids == [1, 2]


def test_follow_context_grows_index_in_place(se):
    p = se.DryProcessor(1.0)
    logits = FakeLogits((1, 10))
    p.follow_context([1, 2], logits)
    first = p._index
    p.follow_context([1, 2, 3], logits)
    assert p._index is first and first.ids == [1, 2, 3]


def test_follow_context_shorter_context_reindexes(se):
    p = se.DryProcessor(1.0)
    logits = FakeLogits((1, 10))
    p.follow_context([1, 2, 3, 4], logits)
    p.follow_context([9, 9], logits)
    assert p._index.ids == [9, 9]


def test_apply_uses_vocab_from_last_axis(se):
    p = se.DryProcessor(1.0)
    logits = FakeLogits((1, 10))
    p._apply(FakeIdx({3: 1.0, 5: 2.0}), logits)
    assert logits.log == [([3, 5], [1.0, 2.0])]


def test_apply_keeps_token_zero(se):
    p = se.DryProcessor(1.0)
    logits = FakeLogits((10,))
    p._apply(FakeIdx({0: 1.0, 3: 2.0}), logits)
    assert logits.log == [([0, 3], [1.0, 2.0])]


def test_apply_drops_token_at_vocab_size(se):
    p = se.DryProcessor(1.0)
    logits = FakeLogits((10,))
    out = p._apply(FakeIdx({10: 1.0}), logits)
    assert logits.log == [] and out is logits
