import importlib.util
import pathlib

SPEC = importlib.util.spec_from_file_location(
    "gemma_window_probe",
    pathlib.Path(__file__).parents[2] / "scripts/research/gemma_window_probe.py",
)


def test_summarize_reports_median_and_min():
    mod = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(mod)
    assert mod.summarize([3.0, 1.0, 2.0]) == {"median": 2.0, "min": 1.0, "n": 3}
