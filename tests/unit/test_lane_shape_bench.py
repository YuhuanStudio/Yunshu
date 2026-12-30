import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import lane_shape_bench as b  # noqa: E402


def test_copies_cover_the_budget():
    n, k = 8192, 2048
    assert b.copies_for(n, k, 768) * n * k // 2 >= 768 << 20
    assert b.copies_for(256, 2048, 1) == 4
