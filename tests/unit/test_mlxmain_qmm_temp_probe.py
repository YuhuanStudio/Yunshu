import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import mlxmain_qmm_temp_probe as m  # noqa: E402


def test_shapes_group_divides_k():
    assert all(k % g == 0 for k, _n, _b, g in m.SHAPES)
