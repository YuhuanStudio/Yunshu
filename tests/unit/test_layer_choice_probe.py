import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "layer_choice_probe",
    pathlib.Path(__file__).resolve().parents[2] / "scripts/research/layer_choice_probe.py",
)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def test_judge_flags_only_driver_branch_differences():
    rows = [
        {"name": "a", "driver_branch": True, "default": "PackedLayer", "select": "PackedLayer"},
        {"name": "b", "driver_branch": False, "default": "PackedLayer", "select": "GenericLayer"},
        {"name": "c", "driver_branch": True, "default": "PackedLayer", "select": "GenericLayer"},
    ]
    assert probe.judge(rows) == ["c"]
