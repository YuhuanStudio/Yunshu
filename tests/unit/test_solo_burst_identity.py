from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "sbi", Path(__file__).parents[2] / "scripts/research/solo_burst_identity.py"
)


def load():
    import sys

    sys.path.insert(0, str(Path(spec.origin).parent))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_compare_flags_a_row_that_differs_from_its_solo_run():
    m = load()
    solo = {"P0": "a", "P1": "b"}
    assert m.compare(solo, [{"P0": "a", "P1": "b"}]) == []
    bad = m.compare(solo, [{"P0": "a", "P1": "x"}, {"P0": "a"}])
    assert len(bad) == 2 and "P1" in bad[0] and "missing" in bad[1]
