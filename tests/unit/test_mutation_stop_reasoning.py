"""Mutation-survivor kills for stop holdback and the reasoning split (MUTATION_1126).

Each test pins a behaviour a plausible one-line mutant of text_utils / reasoning_parser
left unnoticed by the older suites.
"""

from __future__ import annotations

from yunshu_engine.reasoning_parser import (
    GenericReasoningParser,
    close_reasoning_at_tool_call,
    close_unterminated_reasoning,
)
from yunshu_engine.text_utils import StopHoldbackBuffer


def test_take_stopped_reports_mid_buffer_stop_exactly():
    buf = StopHoldbackBuffer(["STOP"])
    assert buf.feed("abSTOPcd") == "ab"
    assert buf.take_stopped() == ""
    assert buf.stop_hit is True
    assert buf.matched == "STOP"
    assert buf.dropped_chars == len("STOPcd")


def test_take_stopped_reports_suffix_stop_exactly():
    buf = StopHoldbackBuffer(["\n\n"])
    assert buf.feed("a") == "a"
    assert buf.feed("\n") == ""
    assert buf.feed("\n") == ""
    assert buf.take_stopped() == ""
    assert buf.stop_hit is True
    assert buf.matched == "\n\n"
    assert buf.dropped_chars == 2


def test_flush_reports_complete_stop_it_dropped():
    buf = StopHoldbackBuffer(["END"])
    assert buf.feed("xEN") == "x"
    assert buf.feed("D!") == ""
    # a final detokenizer flush can complete the stop without feed() seeing it
    buf._buf = "ENDQ"
    assert buf.flush() == ""
    assert buf.stop_hit is True and buf.matched == "END" and buf.dropped_chars == 4


def test_feed_lp_zero_length_token_keeps_its_logprob_in_order():
    buf = StopHoldbackBuffer(["STOP"])
    emitted = []
    for text, lp in (("a", "lp1"), ("", "lp2"), ("b", "lp3")):
        emitted += buf.feed_lp(text, lp)
    assert "".join(t for t, _ in emitted) == "ab"
    assert [lp for _, lp in emitted if lp is not None] == ["lp1", "lp2", "lp3"]


def test_reasoning_tokens_is_quarter_of_reasoning_chars():
    out = GenericReasoningParser().parse("<think>" + "x" * 40 + "</think>ok")
    assert out.reasoning_tokens == 10
    assert GenericReasoningParser().parse("<think>ab</think>ok").reasoning_tokens == 1


def test_reasoning_cycles_are_joined_by_newline():
    out = GenericReasoningParser().parse("<think>a</think>mid<think>b</think>end")
    assert out.reasoning == "a\nb"
    assert out.content == "midend"


def test_tool_call_without_open_reasoning_is_left_alone():
    text = "call: <tool_call>{}"
    assert close_reasoning_at_tool_call(text, prompt_opens_think=False) == text
    assert (
        close_reasoning_at_tool_call("<tool_call>{}", prompt_opens_think=False)
        == "<tool_call>{}"
    )
    assert (
        close_reasoning_at_tool_call("<tool_call>{}", prompt_opens_think=True)
        == "</think><tool_call>{}"
    )


def test_tool_call_after_balanced_think_is_left_alone():
    text = "<think>a</think>then <tool_call>{}"
    assert close_reasoning_at_tool_call(text, prompt_opens_think=False) == text


def test_constrained_reply_never_gets_a_synthetic_close():
    assert (
        close_unterminated_reasoning("positive", True, constrained=True) == "positive"
    )
    assert close_unterminated_reasoning("positive", True) == "positive</think>"


def test_json_payload_with_close_tag_text_is_content_not_reasoning():
    payload = '{"note": "use </think> tags"}'
    out = GenericReasoningParser().parse(payload)
    assert out.reasoning is None
    assert out.content == payload


def test_json_payload_after_reasoning_keeps_inner_tag_text():
    payload = '{"note": "use </think> tags"}'
    out = GenericReasoningParser().parse("<think>r</think>" + payload)
    assert out.reasoning == "r"
    assert out.content == payload
