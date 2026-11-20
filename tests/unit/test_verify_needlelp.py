"""The needle document and the gold-logprob reader, on fake responses (no model, no MLX).

Negative controls: a missing gold token, an empty gold list, a bad depth and a short response all raise ValueError.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import needlelp  # noqa: E402


def _resp(tail: list[tuple[int, float]], head: int = 5) -> list[dict | None]:
    return (
        [None]
        + [{"token_id": 100 + i, "logprob": -0.5} for i in range(head)]
        + [{"token_id": t, "logprob": lp} for t, lp in tail]
    )


def test_document_has_needle_once_at_depth() -> None:
    needle = "The vault code is 7391."
    for depth in needlelp.depths(5):
        prompt, gold = needlelp.document(120, depth)
        assert gold == "7391"
        assert prompt.count(needle) == 1
        assert prompt.endswith("\nQuestion: what is the vault code?\nAnswer: ")
        ratio = prompt.index(needle) / len(prompt)
        assert abs(ratio - depth) <= 0.05, (depth, ratio)


def test_document_is_deterministic() -> None:
    assert needlelp.document(40, 0.3) == needlelp.document(40, 0.3)


def test_document_rejects_bad_depth() -> None:
    with pytest.raises(ValueError):
        needlelp.document(10, -0.01)
    with pytest.raises(ValueError):
        needlelp.document(10, 1.01)


def test_gold_logprob_sums_last_tokens() -> None:
    resp = _resp([(7, -0.25), (3, -1.0), (9, -0.5), (1, -0.25)])
    assert needlelp.gold_logprob(resp, [7, 3, 9, 1]) == pytest.approx(-2.0)


def test_gold_logprob_ignores_earlier_entries() -> None:
    resp = _resp([(7, -0.1)])
    assert needlelp.gold_logprob(resp, [7]) == pytest.approx(-0.1)


def test_gold_logprob_missing_token_raises() -> None:
    resp = _resp([(7, -0.1), (3, -0.2)])
    with pytest.raises(ValueError):
        needlelp.gold_logprob(resp, [7, 4])


def test_gold_logprob_none_entry_in_gold_span_raises() -> None:
    resp = _resp([(7, -0.1)])
    resp[-1] = None
    with pytest.raises(ValueError):
        needlelp.gold_logprob(resp, [7])


def test_gold_logprob_empty_gold_and_short_response_raise() -> None:
    with pytest.raises(ValueError):
        needlelp.gold_logprob(_resp([]), [])
    with pytest.raises(ValueError):
        needlelp.gold_logprob([None], [7, 3])


def test_depths_are_evenly_spaced() -> None:
    assert needlelp.depths() == [0.05, 0.275, 0.5, 0.725, 0.95]
    assert needlelp.depths(1) == [0.05]
    with pytest.raises(ValueError):
        needlelp.depths(0)
