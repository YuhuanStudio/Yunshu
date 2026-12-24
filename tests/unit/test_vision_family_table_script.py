"""The pure parts of the per-family picture cell (scripts/research/vision_family_table.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).parents[2] / "scripts" / "research" / "vision_family_table.py"
_spec = importlib.util.spec_from_file_location("vision_family_table", _PATH)
table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(table)


def _turn(cached=0, tokens=(1,), logprobs=(-0.1,)):
    return {"cached": cached, "tokens": list(tokens), "logprobs": list(logprobs)}


def test_a_restored_turn_must_equal_its_cold_run():
    assert table.judge([_turn(90)], [_turn()], 0.05) == []
    assert table.judge([_turn(90, (2,))], [_turn()], 0.05)
    assert table.judge([_turn(90, logprobs=(-0.9,))], [_turn()], 0.05)
    assert table.judge([_turn(tokens=())], [_turn()], 0.05)
    assert table.judge([_turn()], [_turn(5)], 0.05)


def test_the_answer_is_the_first_number_of_the_reply():
    assert table.right("The number is 862.", 862)
    assert not table.right("8620", 862)
    assert not table.right("", 862)


def test_every_prompt_extends_the_one_before_and_the_last_asks_without_a_picture():
    turns = table.conversation(True, image=str)
    for (before, _), (after, _) in zip(turns, turns[1:], strict=False):
        assert after[: len(before)] == before
    assert (
        turns[-1][0][-1]["content"] == table.RECALL and turns[-1][1] == table.NUMBERS[0]
    )
