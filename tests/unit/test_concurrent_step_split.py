import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "css", Path(__file__).parents[2] / "scripts/research/concurrent_step_split.py"
)


def test_summarize_medians_and_other():
    css = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(css)
    steps = [
        {"total": 0.010, "rows": 4, "cats": {"moe": 0.004}, "calls": {"moe": 40}},
        {"total": 0.012, "rows": 4, "cats": {"moe": 0.006}, "calls": {"moe": 40}},
        {"total": 0.001, "rows": 3, "cats": {}, "calls": {}},
    ]
    out = css.summarize(steps, 4)
    assert out["steps"] == 2 and out["moe_calls"] == 40
    assert out["step_ms"] == 11.0 and out["moe_ms"] == 5.0 and out["other_ms"] == 6.0
