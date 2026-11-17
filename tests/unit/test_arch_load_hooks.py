"""The engine asks the registry for family install hooks instead of branching on a family."""

from yunshu_engine.arch import registry
from yunshu_engine.arch.manifest import LoadHooks
from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks
from yunshu_engine.arch.qwen4.family import QWEN4_MODEL_TYPES


def test_qwen4_config_gets_its_hooks_top_level_or_text_config():
    mt = QWEN4_MODEL_TYPES[0]
    assert isinstance(registry.load_hooks({"model_type": mt}), Qwen4Hooks)
    assert isinstance(
        registry.load_hooks(
            {"model_type": "x", "text_config": {"model_type": mt + "_text"}}
        ),
        Qwen4Hooks,
    )


def test_other_families_get_the_noop_defaults():
    for cfg in ({}, None, {"model_type": "qwen3_5"}, {"model_type": "gemma4"}):
        h = registry.load_hooks(cfg)
        # Qwen3.5 adds only the split-prefill declaration; every other hook is the no-op default
        assert type(h) is LoadHooks or cfg == {"model_type": "qwen3_5"}
        assert isinstance(h, LoadHooks)
        assert not h.own_forward and h.kv_format is None
        w = {"a": 1}
        assert h.collect_weights(w, True) is w
        assert h.prepare_weights(None, w, lambda x: {"b": 2}) == {"b": 2}
        assert h.fingerprint_extra() == {} and h.max_draft(3) is None


def test_hooks_are_per_model_instances():
    mt = QWEN4_MODEL_TYPES[0]
    assert registry.load_hooks({"model_type": mt}) is not registry.load_hooks(
        {"model_type": mt}
    )


def test_qwen4_fingerprint_and_draft_arithmetic():
    h = Qwen4Hooks()
    assert h.fingerprint_extra() == {}
    h._direct_norms = True
    assert h.fingerprint_extra() == {"qwen4_norms": "direct-gamma-v1"}
    assert h.max_draft(None) == 1 and h.max_draft(4) == 3 and h.max_draft(1) == 0
