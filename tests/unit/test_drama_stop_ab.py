"""The A/B script's arithmetic and arguments load without a server."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))


def test_the_script_reads_the_busy_time_over_idle():
    import drama_stop_ab

    assert drama_stop_ab.excess([0.5, 0.6, 0.7], [0.1, 0.1, 0.1]) == 500
    assert "\n\n" in drama_stop_ab.TEXT
