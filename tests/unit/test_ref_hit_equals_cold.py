from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "ref_hit_equals_cold",
    Path(__file__).parents[2] / "scripts/research/ref_hit_equals_cold.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_same_compares_text_and_logprobs():
    a = {"text": "x|y", "logprobs": [-0.1, -0.2]}
    assert m.same(a, dict(a))
    assert not m.same(a, {"text": "x|y", "logprobs": [-0.1, -0.3]})
    assert not m.same(a, {"text": "x|z", "logprobs": [-0.1, -0.2]})
