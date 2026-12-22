"""The SIGBUS repro script's pure parts (no mlx import)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "sigbus_gemma4",
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "sigbus_gemma4.py",
)
assert _spec and _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_classify_and_summary():
    assert mod.classify(-10) == "SIGBUS"
    assert mod.classify(0) == "ok"
    assert mod.classify(1) == "ERR"
    assert mod.summarize("v", [0, -10, -10, 1]) == "v: SIGBUS 2/4 SEGV 0 ERR 1"


def test_variants_unique_and_controls_present():
    assert len(set(mod.VARIANTS)) == len(mod.VARIANTS)
    assert {"model_l1", "model_l1_noplein"} <= set(mod.VARIANTS)


def test_unknown_variant_is_refused():
    assert mod.main(["--variants", "nope"]) == 2
