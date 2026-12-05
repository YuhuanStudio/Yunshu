"""Pure helpers of scripts/research/mlxlm_ref_recall.py (no mlx import)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "mlxlm_ref_recall.py"
)
_spec = importlib.util.spec_from_file_location("mlxlm_ref_recall", _PATH)
assert _spec is not None and _spec.loader is not None
rec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rec)


def test_facts_and_question_match_the_ladder_wording():
    assert rec.facts(2) == (
        "Reference notes. Fact 1: the archive shelf 1 holds ledger volume 10. "
        "Fact 2: the archive shelf 2 holds ledger volume 17."
    )
    assert rec.question(5).startswith(
        "\nQuestion: which ledger volume is on shelf 5? Reply with the number alone"
    )


def test_shelf_and_expected_answer():
    assert rec.shelf_for(1) == 1
    assert rec.shelf_for(3000) == 2000
    assert rec.expected_volume(2000) == 14003


def test_user_message_is_nonce_prefixed_facts_plus_question():
    msg, shelf = rec.user_message(9, nonce="abc")
    assert msg.startswith("[session abc] Reference notes. Fact 1:")
    assert shelf == 6
    assert msg.endswith(rec.question(6))


def test_size_for_rung_converges_within_one_percent_on_linear_counter():
    # a linear fake tokenizer: one token per 5 characters
    def count(msg: str) -> int:
        return len(msg) // 5

    for rung in (65536, 131072):
        plan = rec.size_for_rung(count, rung)
        assert plan["within_1pct"] is True
        assert abs(plan["prompt_tokens_planned"] - rung) <= 0.01 * rung
        assert plan["expected"] == plan["shelf"] * 7 + 3
        assert plan["message"] == rec.user_message(plan["facts"])[0]


def test_first_int_takes_the_first_integer_anywhere():
    assert rec.first_int("24874\n1\n2") == 24874
    assert rec.first_int("The volume is 3874.") == 3874
    assert rec.first_int("no digits") is None
    assert rec.first_int("") is None


def test_verdict_row_right_only_when_first_int_matches_and_no_error():
    ok = rec.verdict_row(
        rung=65536,
        expected=14003,
        text="14003\n1",
        prompt_tokens=65500,
        prompt_tps=900.0,
        peak_gib=20.0,
    )
    assert ok["right"] is True and ok["first_int"] == 14003 and ok["error"] is None
    wrong = rec.verdict_row(
        rung=131072,
        expected=14003,
        text="3874",
        prompt_tokens=131000,
        prompt_tps=800.0,
        peak_gib=30.123456,
    )
    assert wrong["right"] is False and wrong["first_int"] == 3874
    assert wrong["peak_gib"] == 30.123
    err = rec.verdict_row(
        rung=262144,
        expected=1,
        text=None,
        prompt_tokens=262144,
        prompt_tps=None,
        peak_gib=50.0,
        error="RuntimeError('out of memory')",
    )
    assert (
        err["right"] is False
        and err["answer_text"] is None
        and err["error"].startswith("RuntimeError")
    )
