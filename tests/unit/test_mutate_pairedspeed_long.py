"""The mutant table of scripts/research/mutate_pairedspeed_long.py stays in step with pairedspeed.py (every `old` text occurs once)."""

import importlib.util
from pathlib import Path

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "mutate_pairedspeed_long", harness_path("mutate_pairedspeed_long.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_every_mutant_text_occurs_once_and_changes_the_source():
    m = _load()
    src = (ROOT / "python" / m.TARGET).read_text()
    for name in m.MUTANTS:
        assert m.apply(src, name) != src, name
