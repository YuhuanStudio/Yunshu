"""The two TTFT speed cells size their prompts by token target, not by fact count (K-6)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify.executors import speed  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402

TOKENS_PER_FACT = (
    23  # Flash-Next's tokenizer: a reference fact is about 23 tokens, not 14.6
)


def _cell(cell_id: str):
    return next(c for c in load_cells() if c.id == cell_id)


def _fake_count(text: str) -> int:
    return TOKENS_PER_FACT * text.count("Fact ")


def test_speed_ttft_is_sized_by_tokens():
    p = _cell("speed_ttft").params
    assert "tokens" in p and "facts" not in p
    assert p["tokens"] == [1024, 4096, 8192]


def test_speed_ttft_long_is_sized_by_tokens():
    p = _cell("speed_ttft_long").params
    assert "tokens" in p and "facts" not in p
    assert p["tokens"] == [16384, 32768]


def test_token_sizes_land_within_two_percent_at_23_tokens_per_fact():
    for cell_id in ("speed_ttft", "speed_ttft_long"):
        p = _cell(cell_id).params
        for target, (label, n, text) in zip(
            p["tokens"], speed.sized_notes(_fake_count, p), strict=True
        ):
            measured = _fake_count(text)
            assert measured <= target
            assert abs(measured - target) / target <= 0.02, (cell_id, target, measured)
            assert label == speed.fmt_tokens(target)
            assert n == text.count("Fact ")
