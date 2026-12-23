"""The grouped-prefill probe: which tensors it reads and when it fails (CPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "moe_grouped_probe",
    Path(__file__).resolve().parents[2] / "scripts/research/moe_grouped_probe.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_the_first_decoder_layer_is_read_not_the_mtp_head() -> None:
    keys = [
        "mtp.layers.0.mlp.switch_mlp.up_proj.weight",
        "thinker.language_model.model.layers.0.mlp.switch_mlp.up_proj.weight",
        "thinker.language_model.model.layers.1.mlp.switch_mlp.up_proj.weight",
    ]
    assert probe.switch_prefix(keys) == (
        "thinker.language_model.model.layers.0.mlp.switch_mlp"
    )
    assert probe.switch_prefix(keys[:1]) is None


def test_a_difference_a_silent_fallback_or_an_unexpected_refusal_fails() -> None:
    case = {"equal": True, "engaged": 1}
    assert not probe.failed({"refused": None, "cases": [case]})
    assert probe.failed({"refused": None, "cases": [{**case, "equal": False}]})
    assert probe.failed({"refused": None, "cases": [{**case, "engaged": 0}]})
    assert probe.failed({"refused": "self_test_differs"})
    assert not probe.failed({"refused": "device_caps"})
