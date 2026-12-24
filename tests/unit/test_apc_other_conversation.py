"""The verdict of the second-conversation restore probe (B-197)."""

import importlib.util

import pytest

from tests.support.harness_path import harness_path

spec = importlib.util.spec_from_file_location(
    "apc_other_conversation", harness_path("apc_other_conversation.py")
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def _run(toks, cached):
    return {"toks": toks, "lps": [-0.5] * len(toks), "cached": cached, "pt": 40_000}


def test_the_verdict_names_the_first_difference():
    got = probe.compare(_run(["a", "b", "c"], 0), _run(["a", "b", "d"], 32_768), 32_768)
    assert got["equal_prefix"] == 2 and not got["tokens_equal"]
    assert probe.compare(_run(["a"], 0), _run(["a"], 32_768), 32_768)["tokens_equal"]


@pytest.mark.parametrize(("cold", "warm"), [(64, 32_768), (0, 0), (0, 64)])
def test_a_run_that_proves_nothing_is_an_error(cold, warm):
    with pytest.raises(RuntimeError):
        probe.compare(_run(["a"], cold), _run(["a"], warm), 32_768)
