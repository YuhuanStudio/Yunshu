"""A failed choice of an n>1 VLM request fails the request instead of returning fewer choices."""

import pytest

from yunshu_gateway.routers import chat


def test_partial_choice_failure_is_an_error():
    with pytest.raises(RuntimeError):
        chat._collect_vlm_choices([(0, "a", None), RuntimeError("boom")])


def test_all_choices_succeeding_are_sorted():
    res = chat._collect_vlm_choices([(1, "b", None), (0, "a", None)])
    assert [r[0] for r in res] == [0, 1]
