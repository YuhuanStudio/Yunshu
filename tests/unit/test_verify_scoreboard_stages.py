"""M24: the scoreboard attributes GPU minutes to stages (T0)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import scoreboard as sbm  # noqa: E402


def test_stage_gpu_minutes_are_summed_per_stage_and_rendered():
    runs = [
        {
            "overall": "INCONCLUSIVE",
            "gpu_minutes": 94,
            "stages": [
                {"name": "identity", "status": "PASS", "gpu_s": 3780},
                {"name": "speed", "status": "INCONCLUSIVE", "gpu_s": 1800},
            ],
        },
        {
            "overall": "PASS",
            "gpu_minutes": 6,
            "stages": [{"name": "speed", "status": "PASS", "gpu_s": 120}],
        },
        {
            "overall": "PASS",
            "gpu_minutes": 1,
            "stages": [{"name": "apc", "status": "PASS"}],
        },  # older run: no minutes
    ]
    sb = sbm.scoreboard(runs)
    assert sb["stage_gpu_min"] == {"identity": 63.0, "speed": 32.0}
    assert "identity 63.0" in sbm.render(sb)


def test_underpowered_cells_need_history_and_a_median_above_the_tolerance():
    def run(mde):
        return {
            "started": 1,
            "model": "m",
            "stages": [
                {
                    "name": "speed",
                    "numbers": {
                        "pairs": [
                            {"metric": "ttft_warm@128k", "mde_pct": mde, "n_pairs": 3},
                            {"metric": "decode:prose", "mde_pct": 1.0, "n_pairs": 9},
                        ]
                    },
                }
            ],
        }

    h = sbm.cell_mde_history([run(5.7), run(10.7), run(4.0)], "m")
    assert sbm.underpowered(
        h, ["ttft_warm@128k", "decode:prose", "ttft_cold@1k"], 2.0
    ) == {"ttft_warm@128k": 5.7}
    assert (
        sbm.underpowered(sbm.cell_mde_history([run(5.7)], "m"), ["ttft_warm@128k"], 2.0)
        == {}
    )  # one record is not a history
