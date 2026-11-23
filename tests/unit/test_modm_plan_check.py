import importlib.util
from pathlib import Path

_P = Path(__file__).resolve().parents[2] / "scripts/research/modm_plan_check.py"
_spec = importlib.util.spec_from_file_location("modm_plan_check", _P)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_verdict_passes_unrelated_fallbacks():
    assert mod.verdict({"other": {"count": 1, "first": "x"}})[0] == 0


def test_verdict_fails_on_plan_fallbacks():
    for kind in mod.PLAN_FALLBACKS:
        rc, text = mod.verdict({kind: {"count": 1, "first": "boom"}})
        assert rc == 1 and "boom" in text


def test_plan_verdict_requires_a_plan_and_equal_alignment():
    assert mod.verdict_plan(False, 64, 64)[0] == 1
    assert mod.verdict_plan(True, 0, 64)[0] == 1
    assert mod.verdict_plan(True, 64, 64)[0] == 0
    assert mod.verdict_plan(True, 0, 0)[0] == 0
