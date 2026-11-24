"""The plan names the APC arithmetic keys; the strings stay byte-identical to the ones the load-time switch produced."""

import pytest

from tests.support.split_plans import NO_SPLIT, SPLIT
from yunshu_engine import arithmetic_id
from yunshu_engine.kernels import gdn_prefill, nax_prefill


@pytest.mark.parametrize(
    ("chunked", "plan", "expected"),
    [
        (True, SPLIT, "gdn-chunked-pad64-v1"),
        (False, SPLIT, "gdn-step-split-v1"),
        (True, NO_SPLIT, "gdn-chunked-ge64"),
        (False, NO_SPLIT, "gdn-step"),
    ],
)
def test_gdn_kernel_id_strings_are_golden(monkeypatch, chunked, plan, expected):
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    monkeypatch.setitem(gdn_prefill._STATE, "chunked", chunked)
    assert arithmetic_id.gdn_id(plan) == expected


def test_linear_kernel_id_follows_the_plan():
    split_key = "split64-v1+" + nax_prefill.arithmetic_id()
    assert arithmetic_id.linear_id(SPLIT) == split_key
    assert arithmetic_id.linear_id(NO_SPLIT) != split_key
