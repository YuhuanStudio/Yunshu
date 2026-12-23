"""The layout arithmetic of scripts/research/fish_precision_probe.py."""

import importlib.util
from pathlib import Path

import pytest

PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "fish_precision_probe.py"
)
spec = importlib.util.spec_from_file_location("fish_precision_probe", PATH)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_bits_and_group_from_shapes():
    assert run.quantization_of(2048, 256, 32) == (4, 64)
    assert run.quantization_of(2048, 512, 16) == (8, 128)
    with pytest.raises(ValueError):
        run.quantization_of(2048, 255, 32)


def test_the_scripts_it_builds_on_are_there():
    assert run.load_script("fish_thinker_quality").CORPUS
    assert run.load_script(
        "check_fish_thinker_parity", "realmodel"
    ).reference_layer_weights
