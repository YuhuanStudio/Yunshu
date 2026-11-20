import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import mlxmain_load_peak as m  # noqa: E402


def test_peaks_parse():
    assert m.peaks(
        "a active 1 MiB cache 2 MiB peak 106038 MiB, wall 1\npeak 5 MiB"
    ) == [106038, 5]
    assert m.peaks("nothing") == []


def test_footprint_parse():
    assert (
        m.footprint_gib("x [1]: 64-bit    Footprint: 1968 KB (16384") == 1968 * 2**-20
    )
    assert m.footprint_gib("Footprint: 52.3 GB (") == 52.3
    assert m.footprint_gib("nothing") is None
