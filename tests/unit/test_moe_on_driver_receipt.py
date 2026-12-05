"""MS-143: Qwen3.5-MoE runs on the packed round-driver layer; the matrix no longer calls it unimplemented, and a real-model
cell receipts the engine's one log line per load (no mlx needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import runner  # noqa: E402
from yunshu_verify.sources.models import load_catalog  # noqa: E402
from yunshu_verify.spec import load_cells  # noqa: E402


def test_path_matrix_has_no_moe_off_driver_exclusion():
    # source-scan: reads the shipped matrix data (json), not code text
    m = json.loads((ROOT / "python/yunshu_engine/path_matrix.json").read_text())
    assert "moe-off-driver" not in {e["id"] for e in m["exclusions"]}
    base = json.loads((ROOT / "python/yunshu_verify/baseline.json").read_text())
    assert "exclusion:moe-off-driver" not in base["ids"]


def test_forward_supports_names_moe_as_accepted():
    # source-scan: the MoE block names forward.supports accepts (the behaviour pin is test_round_driver_moe, mlx only)
    src = (ROOT / "python/yunshu_engine/arch/qwen35/forward.py").read_text()
    assert "qwen3_5_moe" in src and '"shared_expert"' in src


def test_moe_receipt_cell_selects_on_the_real_moe_row_only():
    cells = list(load_cells())
    row = next(r for r in load_catalog() if r["id"] == "qwen3.5-35b-a3b-4bit")
    assert {"layer_packed", "qwen35_moe"} <= set(row["traits"])
    cell = next(c for c in cells if c.id == "moe_layer_packed")
    assert "Round driver layer: packed" in json.dumps(cell.params, default=str)
    plan = runner.select(
        cells, target="server", traits=set(row["traits"]), tier="release"
    )
    ran = {c.id for c in plan.run}
    assert "moe_layer_packed" in ran
    assert "tiny_layer_packed" not in ran  # that one needs the tiny trait
    dense = {"chat", "tiny", "layer_packed"}
    plan = runner.select(cells, target="server", traits=dense, tier="release")
    assert "moe_layer_packed" not in {c.id for c in plan.run}
