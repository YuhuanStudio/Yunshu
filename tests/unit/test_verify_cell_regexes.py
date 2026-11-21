"""Cell expectations that failed on a correct engine (release runs of 2026-11-21)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from yunshu_verify import expect

SPECS = Path(__file__).parents[2] / "python/yunshu_verify/specs"


def _step(file: str, cell: str, index: int) -> dict:
    return tomllib.loads((SPECS / file).read_text())["cell"][cell]["step"][index]


def test_echo_completion_may_continue_on_a_new_line():
    """A base-model continuation of "The capital of France is" can open with "\\n\\n"; `.` does not match a newline."""
    step = _step("api_k1.toml", "completions_legacy_params", 0)
    want = next(e["matches"] for e in step["expect"] if "matches" in e)
    got = "The capital of France is\n\nThe capital of France is"
    assert expect.OPS["matches"](got, want)
    assert not expect.OPS["matches"](
        "The capital of France is", want
    )  # an echo alone is not a completion
