import importlib.util
from pathlib import Path

_P = Path(__file__).resolve().parents[2] / "scripts/research/modm_native_engaged.py"
_spec = importlib.util.spec_from_file_location("modm_native_engaged", _P)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_verdict_needs_a_positive_count():
    assert mod.verdict({}, "plain_gqa_native")[0] == 1
    assert mod.verdict({"plain_gqa_native": {"count": 0}}, "plain_gqa_native")[0] == 1
    assert mod.verdict({"plain_gqa_native": {"count": 5}}, "plain_gqa_native")[0] == 0
