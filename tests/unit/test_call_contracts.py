"""Regression tests for call-site/signature contracts (model-free).

These bugs were latent because the bad calls sit inside try/except blocks
that swallowed the TypeError, silently disabling the feature. Each test
pins the contract so it can't regress without a unit-test failure. No model
is loaded.
"""

from __future__ import annotations

import inspect

import pytest


def test_lora_linear_uses_r_not_rank():
    # image_engine.py / video_engine.py construct LoRALinear(..., r=<int>).
    from mlx_lm.tuner.lora import LoRALinear

    params = inspect.signature(LoRALinear.__init__).parameters
    assert "r" in params
    assert "rank" not in params


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
