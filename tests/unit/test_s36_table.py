"""SPEC-36 table script: window cells of two slice settings merged into one row per model."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "s36_table", Path(__file__).parents[2] / "scripts/research/s36_table.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules["s36_table"] = m
spec.loader.exec_module(m)


def cell(model, clip, conc, ms, gap, kept):
    return {
        "cell": f"asr:{model}:{clip}:c{conc}",
        "ok": True,
        "max_gap_during_ms": gap,
        "llm_kept": kept,
        "sets": [f"YUNSHU_AUX_SLICE_MS={ms}"],
    }


def test_render_pairs_base_and_cand(tmp_path):
    rows = []
    for conc in (1, 2):
        rows.append(cell("whisper-small", "10s", conc, 0, 150, 0.3))
        rows.append(cell("whisper-small", "10s", conc, 40, 70, 0.4))
    p = tmp_path / "w.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = tmp_path / "s.txt"
    s.write_text(
        json.dumps(
            {
                "model": "whisper-small",
                "set": "libri",
                "slice_ms": 40,
                "metric": "WER",
                "rate": 0.04,
                "rtf": 0.02,
            }
        )
        + "\n"
        + json.dumps(
            {
                "model": "whisper-small",
                "set": "zh",
                "slice_ms": 40,
                "metric": "CER",
                "rate": 0.2,
                "rtf": 0.03,
            }
        )
        + "\n"
    )
    out = m.render(m.window_table(m.load(str(p))), m.parse_score(str(s)), {})
    assert (
        "| whisper-small | 10s | 4.00 / 20.00 | 0.020 | 150 -> 70 / 150 -> 70 | 30 -> 40 / 30 -> 40 | - |"
        in out
    )
