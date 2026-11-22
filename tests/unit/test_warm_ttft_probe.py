from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/research"))
import warm_ttft_probe  # noqa: E402


def test_summarize_takes_medians_over_warm_rows():
    rows = [
        {
            "wall_ms": 30,
            "cached_tokens": 256,
            "durations_ms": {"prefill": 10, "queue": 1},
        },
        {"wall_ms": 50, "cached_tokens": 256, "durations_ms": {"prefill": 30}},
        {
            "wall_ms": 40,
            "cached_tokens": 256,
            "durations_ms": {"prefill": 20, "queue": 3},
        },
    ]
    s = warm_ttft_probe.summarize(rows)
    assert s["wall_ms"] == 40 and s["cached_tokens"] == [256]
    assert s["durations_ms"] == {"prefill": 20, "queue": 2.0}
