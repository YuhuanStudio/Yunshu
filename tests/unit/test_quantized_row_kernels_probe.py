import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "probe",
    Path(__file__).resolve().parents[2]
    / "scripts/research/quantized_row_kernels_probe.py",
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_compare_table_marks_equal_unequal_and_missing():
    stock = [[1, 2], [3, 4]]
    out = probe.compare_table(
        {"stock_rows": stock, "a": [[1, 2], [3, 4]], "b": [[1, 2], [3, 5]], "c": None},
        stock,
    )
    assert out["equals_stock_one_row"] == {
        "stock_rows": True,
        "a": True,
        "b": False,
        "c": None,
    }
    assert out["pairwise"]["stock_rows=a"] is True and out["pairwise"]["a=b"] is False
    assert not any("c" in k.split("=") for k in out["pairwise"])
