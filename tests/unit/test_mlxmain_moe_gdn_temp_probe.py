import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import mlxmain_moe_gdn_temp_probe as m  # noqa: E402


def test_constants():
    assert m.EXPERTS == 512 and m.TOPK == 10
