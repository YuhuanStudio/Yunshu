import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import plain_stock_split as p  # noqa: E402


def test_op_class_and_diff():
    assert p.op_class("affine_gather_qmv_fast_bfloat16_t") == "gather_qmm"
    assert p.op_class("rmsbfloat16") == "norm"
    a = p.class_table({"top": [{"name": "rmsbfloat16", "count": 2, "total_us": 8.0}]})
    b = p.class_table({"top": [{"name": "rmsbfloat16", "count": 1, "total_us": 4.0}]})
    assert p.diff_tables(a, b)[0] == ("norm", 2, 8.0, 1, 4.0)


def test_prim_counts():
    assert p.prim_counts('a [label="Add"]; b [label="Add"]; c [label="Matmul"]') == {
        "Add": 2,
        "Matmul": 1,
    }
