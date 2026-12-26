import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "pic_cold", Path(__file__).parents[2] / "scripts/research/pic_cold.py"
)
cold = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cold)


def test_slices_are_named_and_the_end_is_counted():
    names = [name for name, ms in cold.slices(iter(["encoded", 0, 1]))]
    assert names == ["encoded", "0", "1", "last"]
