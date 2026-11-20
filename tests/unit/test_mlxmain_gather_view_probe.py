import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import mlxmain_gather_view_probe as m  # noqa: E402


def test_constants():
    assert m.EXPERTS * 0 == 0 and m.BITS == 2
