"""Which generic families get split-invariant prefill: decided by structure (compressor / window / routed experts)."""

import json
from pathlib import Path

import pytest

from yunshu_engine.arch.generic import hooks

MODELS = Path("/Volumes/P5Plus/models")


def cfg(**kw):
    return kw


def test_a_kv_compressor_never_qualifies():
    assert not hooks.split_capable(
        cfg(compress_ratios=[0, 4, 128], sliding_window=128, n_routed_experts=256),
        windowed_ok=True,
    )


def test_routed_expert_moe_with_full_attention_qualifies_when_engaged(monkeypatch):
    c = cfg(n_routed_experts=288, layer_types=["linear_attention", "full_attention"])
    assert hooks.split_capable(c, routed_ok=True)
    monkeypatch.setattr(hooks, "ENGAGE_ROUTED_SPLIT", True)
    assert hooks.split_capable(c)


def test_routed_expert_split_is_off_until_the_glm5_burst_identity_is_fixed():
    c = cfg(n_routed_experts=288, layer_types=["linear_attention", "full_attention"])
    assert hooks.ENGAGE_ROUTED_SPLIT is False
    assert not hooks.split_capable(c)


def test_dense_full_attention_stays_on_the_stock_prefill():
    assert not hooks.split_capable(cfg(model_type="llama"))
    assert not hooks.split_capable(cfg(compress_ratios=[0, 0], model_type="x"))


def test_windowed_families_wait_for_the_warm_ttft_decision(monkeypatch):
    w = cfg(sliding_window=512, layer_types=["sliding_attention", "full_attention"])
    assert not hooks.split_capable(w)
    assert hooks.split_capable(w, windowed_ok=True)
    monkeypatch.setattr(hooks, "ENGAGE_WINDOWED_SPLIT", True)
    assert hooks.split_capable(w)


class _Lm:
    def named_modules(self):
        return []


@pytest.mark.parametrize(
    ("conf", "engaged"),
    [
        ({"model_type": "glm5_next", "n_routed_experts": 8}, True),
        ({"model_type": "gemma4", "text_config": {"sliding_window": 512}}, False),
        (
            {
                "model_type": "deepseek_v4",
                "compress_ratios": [4],
                "n_routed_experts": 4,
            },
            False,
        ),
    ],
)
def test_install_follows_the_structure(conf, engaged, monkeypatch):
    monkeypatch.setattr(hooks, "ENGAGE_ROUTED_SPLIT", True)
    h = hooks.GenericHooks()
    h.before_load(conf)
    assert (h.install_split_prefill(_Lm()) == hooks.SPLIT_LABEL) is engaged


@pytest.mark.skipif(not MODELS.exists(), reason="real checkpoints not mounted")
@pytest.mark.parametrize(
    ("name", "capable"),
    [("GLM-5.3-Flash-oQ2e-mtp", True), ("DeepSeek-V4-Flash-0731-oQ2e-mtp", False)],
)
def test_real_checkpoint_configs(name, capable):
    c = json.loads((MODELS / name / "config.json").read_text())
    t = c.get("text_config", c)
    assert hooks.split_capable(t, routed_ok=True) is capable
