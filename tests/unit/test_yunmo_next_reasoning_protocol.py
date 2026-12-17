"""Yunmo-Next's rendered channel frames must not leak into replies."""

from yunshu_engine.reasoning_parser import get_reasoning_parser

MODEL = "Yunmo-Next-1B-Instruct"
ANALYSIS = "<|start|>assistant<|channel|>analysis<|message|>"
FINAL = "<|start|>assistant<|channel|>final<|message|>"


def test_complete_channel_frames_are_split():
    result = get_reasoning_parser(MODEL).parse(
        ANALYSIS + "work it out" + "<|end|>" + FINAL + "answer" + "<|return|>"
    )
    assert result.reasoning == "work it out"
    assert result.content == "answer"


def test_final_frame_has_no_reasoning():
    result = get_reasoning_parser(MODEL).parse(FINAL + "answer" + "<|return|>")
    assert not result.reasoning
    assert result.content == "answer"


def test_stop_inside_final_header_does_not_leak_protocol():
    from yunshu_engine.text_utils import StopHoldbackBuffer

    text = ANALYSIS + "work it out" + "<|end|>" + FINAL + "answer<|return|>"
    stop = "final<|message|>"
    holdback = StopHoldbackBuffer([stop])
    chunks = []
    for char in text:
        chunks.append(holdback.feed(char))
        if holdback.contains_stop():
            chunks.append(holdback.take_stopped())
            break
    result = get_reasoning_parser(MODEL).parse("".join(chunks))
    assert result.reasoning == "work it out"
    assert result.content == ""


def test_prompt_opened_analysis_has_only_the_closing_end_token():
    result = get_reasoning_parser(MODEL).parse(
        "work it out<|end|>" + FINAL + "answer<|return|>"
    )
    assert result.reasoning == "work it out"
    assert result.content == "answer"


def test_no_prefix_of_a_reply_leaks_protocol_text():
    parser = get_reasoning_parser(MODEL)
    text = ANALYSIS + "work it out<|end|>" + FINAL + "answer<|return|>"
    for n in range(len(text) + 1):
        result = parser.parse(text[:n])
        assert "<|" not in (result.reasoning or "") + result.content, text[:n]
        assert "|>" not in (result.reasoning or "") + result.content, text[:n]


def test_other_channels_are_answer_text_and_old_markers_still_work():
    parser = get_reasoning_parser("gpt-oss-20b")
    result = parser.parse(
        "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final<|message|>done<|return|>"
    )
    assert (result.reasoning, result.content) == ("think", "done")
    old = parser.parse("[REASONING]r[/REASONING]a")
    assert (old.reasoning, old.content) == ("r", "a")


def test_gateway_split_uses_the_same_parser():
    from yunshu_gateway.streaming import extract_thinking

    reasoning, answer = extract_thinking(
        ANALYSIS + "work it out<|end|>" + FINAL + "answer<|return|>", MODEL
    )
    assert (reasoning, answer) == ("work it out", "answer")
