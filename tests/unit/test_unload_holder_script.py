import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "unload_holder", Path(__file__).parents[2] / "scripts/research/unload_holder.py"
)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_cases_and_resume():
    assert script.parse_case("a=/m/x") == ("a", "/m/x", "")
    assert script.parse_case("a=/m/x:mtp") == ("a", "/m/x", "mtp")
    with pytest.raises(ValueError):
        script.parse_case("a")
    rows = [{"case": "a"}, {"case": "a"}, {"case": "b"}]
    assert script.done_cases(rows, 2) == {"a"}
