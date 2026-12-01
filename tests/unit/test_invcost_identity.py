import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "invcost_identity",
    Path(__file__).parents[2] / "scripts/research/invcost_identity.py",
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_differing_names_the_arm_and_prompt():
    assert mod.differing({"a": ["x", "y"], "b": ["x", "y"], "c": ["x", "z"]}) == [
        ("c", 1)
    ]
    assert mod.differing({"a": ["x"], "b": ["x"]}) == []
