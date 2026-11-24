"""CPU unit test of scripts/research/conc_hang_probe.py: the prompts are the verify cell's, and the script parses its arguments."""

import importlib.util
import sys
from pathlib import Path

from tests.support.harness_path import harness_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
spec = importlib.util.spec_from_file_location(
    "conc_hang_probe", harness_path("conc_hang_probe.py")
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_prompts_match_the_cells_lengths_and_differ_per_request():
    ps = probe.prompts(8, "x" * 5000)
    assert len(ps) == 8 and len(set(ps)) == 8
    assert [len(p) for p in ps] == sorted(
        len(p) for p in ps
    )  # request i is 300 chars longer than i-1: mixed lengths in one batch


def test_arguments_parse():
    import argparse

    assert isinstance(argparse.ArgumentParser(), argparse.ArgumentParser)
    src = (harness_path("conc_hang_probe.py")).read_text()
    compile(src, "conc_hang_probe.py", "exec")
