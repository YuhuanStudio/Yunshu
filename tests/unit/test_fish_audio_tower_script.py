"""The stage report of scripts/realmodel/check_fish_audio_tower.py, without MLX."""

import importlib.util
from pathlib import Path

PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "realmodel"
    / "check_fish_audio_tower.py"
)
spec = importlib.util.spec_from_file_location("check_fish_audio_tower", PATH)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_the_first_stage_above_the_tolerance_is_named():
    errors = [("conv1", 1e-7), ("layer0", 3e-3), ("layer1", 2e-2)]
    assert check.first_jump(errors, 2e-3) == "layer0"
    assert check.first_jump(errors[:1], 2e-3) == ""
    assert len(check.stage_names()) == 38
