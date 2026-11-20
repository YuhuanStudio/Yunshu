import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "probe",
    Path(__file__).resolve().parents[2]
    / "scripts/research/q4_patch_shared_class_probe.py",
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_verdict_separates_the_three_comparisons():
    assert probe.verdict([1], [2], [2]) == {
        "B_equals_C": True,
        "A_equals_B": False,
        "A_equals_C": False,
    }
    assert probe.verdict([1], [1], [3])["B_equals_C"] is False
