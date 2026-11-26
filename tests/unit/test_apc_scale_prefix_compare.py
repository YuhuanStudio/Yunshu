"""A cache probe compares the prompt with every entry: non-matching entries must not copy a prefix."""

import collections
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine.token_prefix import starts_with


class _Tokens(tuple):
    copied = 0

    def __getitem__(self, i):
        if isinstance(i, slice):
            out = super().__getitem__(i)
            type(self).copied += len(out)
            return out
        return super().__getitem__(i)


def _tier(entries: int, n: int, prompt):
    warm = pytest.importorskip("yunshu_engine.apc_warm")
    tier = object.__new__(warm.WarmTier)
    tier._lock = threading.Lock()
    tier._inflight = collections.OrderedDict()
    rng = np.random.default_rng(3)
    tier.entries = collections.OrderedDict(
        (
            k,
            SimpleNamespace(
                token_ids=tuple(int(x) for x in rng.integers(1, 50000, n)), extra_hash=0
            ),
        )
        for k in range(entries)
    )
    return tier


@pytest.mark.parametrize("entries", [16, 64, 256])
def test_warm_find_copies_no_prefix_for_non_matching_entries(entries):
    n = 2000
    rng = np.random.default_rng(4)
    ids = [int(x) for x in rng.integers(1, 50000, 3 * n)]
    tier = _tier(entries, n, ids)
    tier.entries[entries] = SimpleNamespace(token_ids=tuple(ids[:n]), extra_hash=0)
    tokens = _Tokens(ids)
    _Tokens.copied = 0
    assert tier.find(tokens, 0, len(ids)) == (entries, n, "warm")
    assert _Tokens.copied == n  # the one matching entry; was entries x n


def test_starts_with_equals_the_slice_compare():
    rng = np.random.default_rng(5)
    base = tuple(int(x) for x in rng.integers(0, 5, 40))
    for n in range(0, 45):
        for flip in (None, 0, n // 2, n - 1, max(0, n - 2)):
            stored = list(base[:n])
            if flip is not None and 0 <= flip < len(stored):
                stored[flip] += 1
            stored = tuple(stored)
            assert starts_with(base, stored) is (base[: len(stored)] == stored)
