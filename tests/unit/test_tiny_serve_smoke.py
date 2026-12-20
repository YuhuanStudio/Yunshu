"""The tiny serve smoke script refuses a port outside the worker range and judges a completion fail-closed (CPU)."""

import importlib.util
from pathlib import Path

import pytest

path = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "tiny_serve_smoke.py"
)
spec = importlib.util.spec_from_file_location("tiny_serve_smoke", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


@pytest.mark.parametrize("port", [8000, 18989, 19000])
def test_ports_outside_the_worker_range_are_refused(port):
    with pytest.raises(SystemExit):
        mod.check_port(port)


def test_a_real_completion_passes_and_anything_else_fails():
    good = {
        "choices": [{"message": {"content": "hi"}}],
        "usage": {"completion_tokens": 2},
    }
    assert mod.completion_ok(good) is None
    assert mod.completion_ok({}) == "no choices"
    assert (
        mod.completion_ok({"choices": [{"message": {"content": "x"}}]})
        == "no completion tokens"
    )
    empty = {
        "choices": [{"message": {"content": ""}}],
        "usage": {"completion_tokens": 3},
    }
    assert mod.completion_ok(empty) == "empty message"
