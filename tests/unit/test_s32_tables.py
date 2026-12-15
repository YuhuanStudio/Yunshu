import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

import s32_tables  # noqa: E402


def test_tables_read_complete_results_only(tmp_path):
    ok = tmp_path / "gap-cand-warm-1"
    ok.mkdir()
    (ok / "res.json").write_text(
        json.dumps(
            {
                "complete": True,
                "row_a": {"gap_max_during_ms": 1000.0},
                "row_b": {"ttft_ms": 1100.0},
            }
        )
    )
    bad = tmp_path / "gap-base-warm-1"
    bad.mkdir()
    (bad / "res.json").write_text(json.dumps({"complete": False}))
    assert s32_tables.gap_rows(tmp_path) == [("cand", "warm", 1, 1000.0, 1100.0)]
    c = tmp_path / "conc-cand-32768-c4-r2"
    c.mkdir()
    (c / "res.json").write_text(
        json.dumps(
            {
                "complete": True,
                "wall_agg": 100.0,
                "sum_dec": 120.0,
                "prompt_ms_median": 10.0,
                "prompt_ms_max": 20.0,
                "active_max_gib": 40.0,
                "after_cell": {"peak_gib": 45.0},
                "streams": [{"decode_tok_s": 30.0}, {"decode_tok_s": 34.0}],
            }
        )
    )
    (row,) = s32_tables.conc_rows(tmp_path)
    assert (row["arm"], row["ctx"], row["c"], row["rnd"], row["per_row"]) == (
        "cand",
        32768,
        4,
        2,
        32.0,
    )
