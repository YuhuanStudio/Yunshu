"""Mutation-survivor kills, round 2 (MUTATION2_1127): stop holdback and the reasoning parser."""

from __future__ import annotations

from yunshu_engine.reasoning_parser import tool_call_marker_id
from yunshu_engine.text_utils import StopHoldbackBuffer


def test_no_complete_stop_is_reported_as_minus_one():
    buf = StopHoldbackBuffer(["STOP", "END"])
    buf._buf = "abc"
    assert buf._first_stop_pos() == -1
    assert buf._locate("abc") == (-1, None)
    assert buf._locate("xxENDSTOP") == (2, "END")  # the earlier occurrence wins
    assert buf._locate("xSTOPEND") == (1, "STOP")


class _Tok:
    def __init__(self, ids):
        self.ids = ids

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return self.ids


def test_tool_call_marker_id_needs_exactly_one_token():
    assert tool_call_marker_id(_Tok([151657])) == 151657
    assert tool_call_marker_id(_Tok([])) is None
    assert tool_call_marker_id(_Tok([5, 6])) is None
    assert tool_call_marker_id(_Tok([5, 6, 7])) is None
