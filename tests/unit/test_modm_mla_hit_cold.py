import importlib.util
from pathlib import Path

_P = Path(__file__).resolve().parents[2] / "scripts/research/modm_mla_hit_cold.py"
_spec = importlib.util.spec_from_file_location("modm_mla_hit_cold", _P)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_parse_suffixes():
    assert mod.parse_suffixes("1, 8,9") == [1, 8, 9]


def test_parse_suffixes_rejects_empty_and_zero():
    for bad in ("", "0", "4,0"):
        try:
            mod.parse_suffixes(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_verdict():
    assert mod.verdict([(1, True, 0.0), (8, True, 0.0)])[0] == 0
    rc, text = mod.verdict([(1, False, 1e-3), (8, True, 0.0)])
    assert rc == 1 and "1" in text
