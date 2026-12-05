"""The pair-bits script's CPU part."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import sdpa_pair_bits as pair  # noqa: E402


def test_differing_lists_the_unequal_key_counts_in_order():
    assert pair.differing({1024: False, 1000: True, 1056: False}) == [1024, 1056]
    assert pair.differing({}) == []
