"""The served base / candidate comparison fails on any difference and on a missing arm (CPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "moe_prefill_serve_compare",
    Path(__file__).resolve().parents[2]
    / "scripts/research/moe_prefill_serve_compare.py",
)
cmp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cmp)


def test_identical_arms_pass_and_a_difference_or_a_gap_fails() -> None:
    arm = {name: {"text": "a", "logprobs": [1.0]} for name in cmp.PROMPTS}
    assert cmp.differences(arm, dict(arm)) == []
    assert cmp.differences(arm, {**arm, "long": {"text": "a", "logprobs": [1.5]}}) == [
        "long"
    ]
    assert cmp.differences(arm, {k: v for k, v in arm.items() if k != "mid"}) == ["mid"]
    empty = {name: {"text": ""} for name in cmp.PROMPTS}
    assert cmp.differences(empty, empty) == list(cmp.PROMPTS)
