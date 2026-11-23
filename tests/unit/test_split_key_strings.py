"""P-3: the APC arithmetic keys take the load's split decision as an argument; the strings stay byte-identical to the ones
the family-scoped switch produced, and a held decision wins over the switch."""

import pytest

from yunshu_engine.blocks import linear
from yunshu_engine.kernels import gdn_prefill, nax_prefill


@pytest.mark.parametrize(
    ("chunked", "split", "expected"),
    [
        (True, True, "gdn-chunked-pad64-v1"),
        (False, True, "gdn-step-split-v1"),
        (True, False, "gdn-chunked-ge64"),
        (False, False, "gdn-step"),
    ],
)
def test_gdn_kernel_id_strings_are_golden(monkeypatch, chunked, split, expected):
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    monkeypatch.setitem(gdn_prefill._STATE, "chunked", chunked)
    monkeypatch.setitem(gdn_prefill._STATE, "split", split)
    assert gdn_prefill.kernel_id() == expected
    assert gdn_prefill.kernel_id(split) == expected
    monkeypatch.setitem(gdn_prefill._STATE, "split", not split)
    assert gdn_prefill.kernel_id(split) == expected  # the held decision wins


def test_prefill_kernel_id_follows_the_held_decision(monkeypatch):
    split_key = "split64-v1+" + nax_prefill.arithmetic_id()
    monkeypatch.setitem(gdn_prefill._STATE, "enabled", True)
    monkeypatch.setitem(gdn_prefill._STATE, "split", False)
    assert linear.prefill_kernel_id(True) == split_key
    monkeypatch.setitem(gdn_prefill._STATE, "split", True)
    assert linear.prefill_kernel_id() == split_key
    assert linear.prefill_kernel_id(False) != split_key
