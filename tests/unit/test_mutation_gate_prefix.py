"""Mutation-survivor kills for the reasoning gate, extract_thinking and the token-prefix test (MUTATION_1126)."""

from __future__ import annotations

import numpy as np

from yunshu_engine.reasoning_gate import ReasoningGate, ThinkGatedGuide, make_gate
from yunshu_engine.token_prefix import starts_with
from yunshu_gateway.streaming import extract_thinking


def test_extract_thinking_joins_blocks_with_a_newline_and_strips_content():
    assert extract_thinking("<think>a</think>b<think>c</think>d") == ("a\nc", "bd")
    assert extract_thinking("<think>a</think>  b  ") == ("a", "b")


def test_gate_blocks_stop_and_implicit_ends_but_never_the_close_token():
    gate = ReasoningGate(5, [2, 5], [9])
    assert gate.blocked == (2, 9)


def test_gate_closes_only_on_the_close_token_and_can_be_restored():
    report: dict = {}
    gate = ReasoningGate(5, [2], report=report)
    gate.feed(3)
    assert gate.open is True and report["enforced"] is False
    gate.feed(5)
    assert gate.open is False and report["enforced"] is True
    gate.restore_open(True)
    assert gate.open is True and report["enforced"] is False


def test_make_gate_exists_only_when_the_prompt_opened_thinking():
    assert make_gate(prompt_opens_thinking=False, close_id=5, eos_ids=[2]) is None
    assert make_gate(prompt_opens_thinking=True, close_id=None, eos_ids=[2]) is None
    assert make_gate(prompt_opens_thinking=True, close_id=5, eos_ids=[2]) is not None


class _Inner:
    words = 2

    def __init__(self):
        self.fed, self.restored = [], []

    def mask(self):
        return "inner-mask"

    def feed(self, token):
        self.fed.append(token)
        return "inner"

    def checkpoint(self):
        return "cp"

    def restore(self, saved):
        self.restored.append(saved)


def test_gated_guide_masks_exactly_the_blocked_bits_while_open():
    guide = ThinkGatedGuide(_Inner(), ReasoningGate(5, [2, 33], [9]))
    row = guide.mask().view(np.uint32)
    expected = np.full(2, 0xFFFFFFFF, dtype=np.uint32)
    expected[0] &= np.uint32(~((1 << 2) | (1 << 9)) & 0xFFFFFFFF)
    expected[1] &= np.uint32(~(1 << 1) & 0xFFFFFFFF)
    assert row.tolist() == expected.tolist()


def test_gated_guide_feeds_the_inner_guide_only_after_the_close():
    inner = _Inner()
    guide = ThinkGatedGuide(inner, ReasoningGate(5, [2]))
    assert guide.feed(7) is True and inner.fed == []
    assert guide.feed(5) is True and inner.fed == [] and guide.gate.open is False
    assert guide.feed(8) == "inner" and inner.fed == [8]
    assert guide.mask() == "inner-mask"


def test_gated_guide_checkpoint_carries_the_gate_state():
    inner = _Inner()
    guide = ThinkGatedGuide(inner, ReasoningGate(5, [2]))
    assert guide.checkpoint() == (True, "cp")
    guide.feed(5)
    assert guide.checkpoint() == (False, "cp")
    guide.restore((True, "cp"))
    assert guide.gate.open is True and inner.restored == ["cp"]


def test_starts_with_boundaries():
    assert starts_with((1, 2, 3), (1, 2, 3)) is True
    assert starts_with((1, 2), (1, 2, 3)) is False
    assert starts_with((1, 2, 3), ()) is True
    # first, middle and last agree: only the full compare sees the difference
    assert starts_with((1, 9, 3, 4, 5), (1, 2, 3, 4, 5)) is False
