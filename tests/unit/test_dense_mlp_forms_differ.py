"""DenseMLP.rows (decode batch, one row-exact ``linear``) and DenseMLP.packed (segments, per-segment lane projections) are two forms."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "python/yunshu_engine/blocks/mlp.py"


def _method(cls: str, name: str) -> str:
    text = SRC.read_text()
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return ast.get_source_segment(text, item) or ""
    raise AssertionError(f"{cls}.{name} missing")


def test_rows_runs_every_projection_through_the_given_row_exact_linear():
    src = _method("DenseMLP", "rows")
    assert src.count("linear(") == 3 and "_project" not in src and "spans" not in src


def test_packed_projects_per_segment_with_lane_projections():
    src = _method("DenseMLP", "packed")
    assert src.count("_project(") == 3 and "spans" in src and "lane" in src
