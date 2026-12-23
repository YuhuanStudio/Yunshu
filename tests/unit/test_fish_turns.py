"""The position report of scripts/research/fish_turns.py, without a model."""

import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "scripts" / "research" / "fish_turns.py"
spec = importlib.util.spec_from_file_location("fish_turns", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_the_closest_entry_and_where_it_differs():
    entries = [([1, 2, 9], 0), ([1, 2, 3, 4], 0)]
    assert run.closest(entries, [1, 2, 3, 5]) == (entries[1], 3)
    assert run.closest([], [1]) is None
    text = run.around([65, -7, -8, 66, 67], 3, lambda ids: "".join(map(chr, ids)))
    assert text == "'A<media><media>' | 'BC'"
