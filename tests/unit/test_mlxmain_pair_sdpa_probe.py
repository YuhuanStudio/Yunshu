import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import mlxmain_pair_sdpa_probe as m  # noqa: E402


def test_modes():
    assert m.pair_modes() == ["none", "causal", "array"]
