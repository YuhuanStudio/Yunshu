from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location(
    "s31_table", ROOT / "scripts/research/s31_table.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules["s31_table"] = m
spec.loader.exec_module(m)


def test_tables_render_cells_failures_and_recall(tmp_path):
    p = tmp_path / "win-x.jsonl"
    rows = [
        {"cell": "ane:bgebase:c1", "arm": "ane:bgebase", "conc": 1, "ok": True, "aux_p50_s": 0.04, "aux_p95_s": 0.05, "calls": 90,
         "llm_alone_tps": 200.0, "llm_during_tps": 190.0, "llm_kept": 0.95, "max_gap_during_ms": 30.0, "p95_gap_alone_ms": 15.0,
         "cpu_s_per_call": 0.0036, "quality": {"order_same": True, "spearman": 1.0}},
        {"cell": "gpu:bgem3:c2", "ok": False, "error": "boom"},
        {"step": "recall", "chunks": 1200, "queries": 100, "ane_embed_s": 20.0,
         "ane_vs_gpu": {"recall@10": 0.97, "top1_same": 0.99, "cos_min": 0.999, "cos_mean": 0.9995},
         "gpu_batch5_vs_batch32": {"recall@10": 0.99, "top1_same": 1.0, "cos_min": 0.9999, "cos_mean": 1.0}},
    ]  # fmt: skip
    p.write_text("\n".join(json.dumps(r) for r in rows))
    loaded = m.load([str(p)])
    t = m.cell_table(loaded)
    assert (
        "ane:bgebase" in t
        and "0.95" in t
        and "order_same=True" in t
        and "FAILED: boom" in t
    )
    r = m.recall_table(loaded)
    assert "0.97" in r and "1200 chunks" in r
