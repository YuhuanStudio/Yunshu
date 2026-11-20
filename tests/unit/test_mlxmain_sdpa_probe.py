import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import mlxmain_sdpa_probe as m  # noqa: E402


def test_modes():
    assert m.modes(2048, 32768) == ["causal", "array_bool", "array_add"]
