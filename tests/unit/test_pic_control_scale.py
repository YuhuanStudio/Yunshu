"""The refiner patch of the ControlNet probe is taken off again."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def test_the_patch_is_taken_off(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "research"))
    spec = importlib.util.spec_from_file_location(
        "pic_zimage_control_scale",
        ROOT / "scripts" / "research" / "pic_zimage_control_scale.py",
    )
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    transformer = SimpleNamespace(noise_refiner=[1, 2])
    branch = SimpleNamespace(control_noise_refiner=[3, 4])
    controlled = SimpleNamespace(transformer=transformer, controlnet=branch)
    before = (dict(vars(transformer)), dict(vars(branch)))
    with probe.refiner_hints_in_main(controlled, 0.7):
        assert transformer.noise_refiner != [1, 2]
    assert "noise_refiner" not in vars(transformer) or vars(transformer) == before[0]
