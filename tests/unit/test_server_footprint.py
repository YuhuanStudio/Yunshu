import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[2] / "scripts/research/server_footprint.py"
_s = importlib.util.spec_from_file_location("server_footprint", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

SAMPLE = """
  Dirty      Clean  Reclaimable    Regions    Category
    ---        ---          ---        ---    ---
 30.2 GB        0 B          0 B          9    IOAccelerator
 416 KB      1.5 GB          0 B          5    mapped file
    ---        ---          ---        ---    ---
 30.2 GB      1.5 GB          0 B        560    TOTAL
"""


def test_parse_footprint_reads_categories():
    cats = m.parse_footprint(SAMPLE)
    assert cats["IOAccelerator"]["dirty"] == int(30.2 * (1 << 30))
    assert cats["mapped file"]["clean"] == int(1.5 * (1 << 30))
    assert cats["TOTAL"]["dirty"] == cats["IOAccelerator"]["dirty"]


def test_missing_total_raises():
    with pytest.raises(ValueError):
        m.parse_footprint("nothing here")
