"""The dot parser and the step census of scripts/research/fn_graph_census.py (CPU only)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "fn_graph_census", Path(__file__).parents[2] / "scripts/research/fn_graph_census.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

DOT = """digraph {
{ 1 [label ="Matmul", shape=rectangle]; }
"A" -> 1
{ 2 [label ="Reshape", shape=rectangle]; }
{ 3 [label ="CustomKernel", shape=rectangle]; }
{ 4 [label ="Add", shape=rectangle]; }
}"""


def test_parse_and_census_dedupe_views():
    g = mod.parse_dot(DOT)
    assert g == {"1": "Matmul", "2": "Reshape", "3": "CustomKernel", "4": "Add"}
    out = mod.census([g, {"4": "Add", "5": "Add"}])
    assert out["nodes"] == 6 and out["dispatch_like"] == 5
    assert out["by_primitive"]["Add"] == 3
