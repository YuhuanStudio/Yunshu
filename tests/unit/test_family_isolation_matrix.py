import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "matrix",
    Path(__file__).resolve().parents[2] / "scripts/research/family_isolation_matrix.py",
)
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)


def test_cells_cover_alone_and_every_other_family():
    cells = matrix.cells(["a", "b", "c"])
    assert (
        ("a", None) in cells
        and ("a", "b") in cells
        and ("a", "c") in cells
        and ("a", "a") not in cells
    )
    assert len(cells) == 9


def test_judge_names_the_leaking_family_and_fails_closed():
    d = {("a", None): "1", ("a", "b"): "1", ("b", None): "2", ("b", "a"): "3"}
    out = matrix.judge(d, ("a", "b"))
    assert out["families"]["b"]["leaks"] == ["a"] and out["ok"] is False
    assert matrix.judge({("a", None): None}, ("a",))["ok"] is False
    assert matrix.judge({("a", None): "1"}, ("a", "z"))["missing_required"] == ["z"]
    assert (
        matrix.judge(
            {("a", None): "1", ("a", "b"): "1", ("b", None): "2", ("b", "a"): "2"},
            ("a", "b"),
        )["ok"]
        is True
    )
