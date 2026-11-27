"""The engine asks the registry for family install hooks instead of branching on a family."""

import json

from yunshu_engine.arch import registry
from yunshu_engine.arch.generic.hooks import GenericHooks
from yunshu_engine.arch.manifest import LoadHooks
from yunshu_engine.arch.qwen4 import ple_parallel, ple_prepare, ple_ssd
from yunshu_engine.arch.qwen4.family import QWEN4_MODEL_TYPES
from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks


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
        assert type(h) in (LoadHooks, GenericHooks) or cfg == {"model_type": "qwen3_5"}
        assert isinstance(h, LoadHooks)
        assert not h.own_forward and h.kv_format is None
        w = {"a": 1}
        assert h.collect_weights(w, True) is w
        assert h.prepare_weights(None, w, lambda x: {"b": 2}) == {"b": 2}
        assert h.fingerprint_extra() == {}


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
    from yunshu_engine.arch import registry
    from yunshu_engine.runner_build import _max_draft

    traits = registry.traits("qwen4_exp")
    assert (
        _max_draft(traits, None) == 1
        and _max_draft(traits, 4) == 3
        and _max_draft(traits, 1) == 0
    )


def test_base_hooks_leave_the_ple_table_alone():
    h = LoadHooks()
    assert h.ple_from_files({"text_config": {}}, "/m") is False
    assert h.is_external_tensor("model.ple.ple_embedding.ngram_embedding.x") is False
    assert h.install_parallel_reads(4) is None
    assert h.external_bytes_read("/m") == 0


def test_qwen4_hooks_delegate_to_the_ple_modules(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(
        ple_ssd, "external_ple", lambda c, p: seen.append(("ext", c, p)) or True
    )
    monkeypatch.setattr(ple_ssd, "is_ple_tensor", lambda k: k.startswith("PLE"))
    monkeypatch.setattr(ple_ssd, "bytes_read_from_files", lambda p: 123)
    monkeypatch.setattr(ple_parallel, "install", lambda n: seen.append(("par", n)))
    h = Qwen4Hooks()
    assert h.ple_from_files({"x": 1}, tmp_path) is True
    assert h.is_external_tensor("PLE.w") and not h.is_external_tensor("dense.w")
    assert h.external_bytes_read(tmp_path) == 123
    h.install_parallel_reads(4)
    assert seen == [("ext", {"x": 1}, tmp_path), ("par", 4)]


def _write_config(path, config):
    (path / "config.json").write_text(json.dumps(config))


def test_external_bytes_read_is_zero_without_a_readable_config(tmp_path):
    assert registry.external_bytes_read(tmp_path) == 0
    (tmp_path / "config.json").write_text("{not json")
    assert registry.external_bytes_read(tmp_path) == 0


def test_external_bytes_read_asks_the_serving_arch(monkeypatch, tmp_path):
    monkeypatch.setattr(ple_ssd, "bytes_read_from_files", lambda p: 777)
    _write_config(tmp_path, {"model_type": QWEN4_MODEL_TYPES[0]})
    assert registry.external_bytes_read(tmp_path) == 777
    _write_config(tmp_path, {"model_type": "glm5_next"})
    assert registry.external_bytes_read(tmp_path) == 0


def test_prepare_module_is_the_qwen4_repack_job_for_qwen4_only(tmp_path):
    assert registry.prepare_module(tmp_path) is None
    _write_config(tmp_path, {"model_type": QWEN4_MODEL_TYPES[0]})
    assert registry.prepare_module(tmp_path) is ple_prepare
    _write_config(tmp_path, {"model_type": "glm5_next"})
    assert registry.prepare_module(tmp_path) is None
