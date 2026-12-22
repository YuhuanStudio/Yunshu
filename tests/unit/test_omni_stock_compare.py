"""The verdicts of scripts/research/omni_stock_compare.py and the turns of realtime_long_talk.py."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "scripts" / "research"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_what_counts_as_broken():
    broken = load("omni_stock_compare").broken
    assert broken("Seven plus five is twelve.", 9) == ""
    assert broken("Paris<|im_start|>user", 9)
    assert broken("Paris", 200)
    assert broken("tsk " * 40, 90)


def test_ten_turns_in_two_languages():
    turns = load("realtime_long_talk").TURNS
    assert len(turns) == 10 and sum(t.isascii() for t in turns) == 7
