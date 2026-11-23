"""PM-TTFT-LONG-SIZES: --ctx reaches the cold-TTFT cell of the long suite, end to end (suite -> stage -> cell -> tokens)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import (
    ab,  # noqa: E402
    abrun,  # noqa: E402
)
from yunshu_verify import pairedspeed as ps  # noqa: E402


def test_long_suite_runs_the_speed_long_stage_and_ttft_long_is_its_own_suite():
    assert "speed_long" in ab.SUITES["long"]
    assert "ab_speed_ttft_long" in ab.STAGES["speed_long"]["cells"]
    assert ab.SUITES["ttft-long"] == ("speed_ttft_long",)


def test_ctx_reaches_the_planned_ttft_long_cell_as_tokens():
    overrides = abrun.round_cell_overrides("32768,131072")
    assert overrides["ab_speed_ttft_long"] == {"tokens": [32768, 131072]}
    plan = abrun.pick_cells(["ab_speed_ttft_long"], frozenset({"chat"}), overrides)
    (cell,) = plan.run
    assert cell.params["tokens"] == [32768, 131072]


def test_ctx_integer_spelling_parses_to_token_targets():
    assert ps.ctx_sizes("32768,131072") == [32768, 131072]
