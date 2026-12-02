"""scripts/research/lane_splitk.py helpers (CPU only)."""

import importlib.util
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "scripts/research"
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("lane_splitk", root / "lane_splitk.py")
ls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ls)


def test_best_picks_lowest():
    assert ls.best({1: 90.0, 2: 70.0, 4: 80.0}) == 2
