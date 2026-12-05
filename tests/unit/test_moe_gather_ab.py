import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[2] / "scripts/research/moe_gather_ab.py"
_s = importlib.util.spec_from_file_location("moe_gather_ab", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)


def test_same_rows_share_every_expert():
    t = m.routes(4, "same")
    assert len(t) == 4 and m.unique_experts(t) == m.TOPK


def test_distinct_rows_overlap_little():
    t = m.routes(4, "distinct")
    assert all(len(set(r)) == m.TOPK for r in t)
    assert m.unique_experts(t) > m.TOPK


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        m.routes(2, "x")
