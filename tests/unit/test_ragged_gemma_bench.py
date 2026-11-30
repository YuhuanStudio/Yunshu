"""The Gemma ragged-attention bench builds ragged cells for both layer kinds (CPU; the kernels run through gpuq)."""

from __future__ import annotations

import importlib.util
import pathlib

path = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "ragged_gemma_bench.py"
)
spec = importlib.util.spec_from_file_location("ragged_gemma_bench", path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_cells_cover_both_layer_kinds_with_ragged_global_rows():
    cells = bench.cells(bench.SHAPES, [1, 4])
    kinds = {(c["model"], c["kind"]) for c in cells}
    assert kinds == {
        ("e2b", "sliding"),
        ("e2b", "global"),
        ("e4b", "sliding"),
        ("e4b", "global"),
    }
    sliding = [c for c in cells if c["kind"] == "sliding" and c["rows"] == 4]
    assert all(set(c["lengths"]) == {512} and c["D"] == 256 for c in sliding)
    glob = [c for c in cells if c["kind"] == "global" and c["rows"] == 4]
    assert all(len(set(c["lengths"])) == 4 and c["D"] == 512 for c in glob)
    assert {c["layers"] for c in cells if c["model"] == "e2b"} == {28, 7}
