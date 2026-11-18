"""model_card._speculative asks the arch registry whether a config is a speculative family (H-2, model_card.py leaves the ALLOW).

The old code read ``model_type in (qwen3_5, qwen3_6, qwen3_5_moe)`` or ``is_qwen4_family(config)``. The new one reads
``registry.is_spec_model_type`` on the top-level type and on ``text_config.model_type``. Frozen table of (top, text) pairs: the
rows below are the same under both, except the marked one, a deliberate widening (a non-speculative wrapper whose text config is a
Qwen3.5 type now counts, as the engine's own spec choice reads the same manifests); a scan of 91 real config.json files (the
models dir, the library root and the Hugging Face cache) found no config where the two differ.
"""

from __future__ import annotations

import pytest

from yunshu_engine.arch import registry
from yunshu_engine.arch.qwen4.family import is_qwen4_family


def _old(config):
    return config.get("model_type") in (
        "qwen3_5",
        "qwen3_6",
        "qwen3_5_moe",
    ) or is_qwen4_family(config)


def _new(config):
    text = config.get("text_config")
    return registry.is_spec_model_type(config.get("model_type")) or (
        isinstance(text, dict) and registry.is_spec_model_type(text.get("model_type"))
    )


ROWS = [
    ({"model_type": "qwen3_5"}, True),
    ({"model_type": "qwen3_6"}, True),
    ({"model_type": "qwen3_5_moe"}, True),
    ({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}, True),
    ({"model_type": "qwen4_exp"}, True),
    ({"model_type": "other", "text_config": {"model_type": "qwen4_exp"}}, True),
    ({"model_type": "llama"}, False),
    ({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}, False),
    ({"model_type": "glm5_next"}, False),
    ({}, False),
    ({"model_type": None, "text_config": None}, False),
]


@pytest.mark.parametrize("config,want", ROWS)
def test_the_registry_read_equals_the_old_tuple_on_every_frozen_row(config, want):
    assert bool(_old(config)) is want
    assert bool(_new(config)) is want


def test_the_one_deliberate_widening_is_marked():
    config = {"model_type": "other", "text_config": {"model_type": "qwen3_5"}}
    assert bool(_old(config)) is False
    assert bool(_new(config)) is True
