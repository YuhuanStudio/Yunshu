import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import engine_inproc_rate as e  # noqa: E402


def test_rate():
    assert e.rate([0.0, 0.5, 1.0], 2) == pytest.approx(2.0)
    with pytest.raises(RuntimeError):
        e.rate([0.0], 2)
