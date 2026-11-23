import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "recover_idle_wired",
    Path(__file__).parents[2] / "scripts/research/recover_idle_wired.py",
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_verdict_fails_closed():
    assert mod.verdict(0, 100, 0, True)["pass"]
    assert not mod.verdict(0, 0, 0, True)["pass"]  # the hold never engaged
    assert not mod.verdict(0, 100, 100, True)["pass"]  # never returned
