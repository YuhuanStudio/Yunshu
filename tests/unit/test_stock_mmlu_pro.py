from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import stock_mmlu_pro as sm  # noqa: E402

ITEMS = [
    {
        "id": "a",
        "question": "q1",
        "choices": ["x", "y"],
        "labels": ["A", "B"],
        "answer": "B",
    },
    {
        "id": "b",
        "question": "q2",
        "choices": ["x", "y"],
        "labels": ["A", "B"],
        "answer": "A",
    },
]


def test_run_items_scores_with_the_executors_prompt_and_extraction():
    seen = []

    def gen(prompt):
        seen.append(prompt)
        return "The answer is B" if "q1" in prompt else "B"

    rows, acc = sm.run_items(gen, ITEMS)
    assert [r["ok"] for r in rows] == [True, False] and acc == 0.5
    assert seen[0].startswith("Answer the following question.") and seen[0].endswith(
        "Answer:"
    )


def test_an_empty_item_list_scores_zero():
    assert sm.run_items(lambda p: "A", [])[1] == 0.0
