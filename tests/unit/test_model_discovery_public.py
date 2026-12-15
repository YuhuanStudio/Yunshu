"""The public model-scan API (gateway and CLI both consume it) and the card's kind rules from engine_kind tables."""

from __future__ import annotations

import json

from yunshu_engine import model_card
from yunshu_engine import model_discovery as md
from yunshu_engine.arch.formats import engine_kind as ek


def _model(base, name, config=None, shards=("model.safetensors",)):
    d = base / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(config or {"model_type": "llama"}))
    for s in shards:
        (d / s).write_bytes(b"x" * 8)
    return d


def test_scan_models_dir_finds_flat_and_org_layouts_with_size_and_type(tmp_path):
    _model(tmp_path, "flat")
    _model(tmp_path, "org/nested")
    rows = md.scan_models_dir(tmp_path, detect=lambda p: "LLM")
    assert [r["name"] for r in rows] == ["flat", "org/nested"]
    assert all(
        r["type"] == "LLM" and r["size"] > 0 and r["source"] == "models-dir"
        for r in rows
    )
    assert md.scan_models_dir(tmp_path, detect_types=False)[0]["type"] == "UNKNOWN"


def test_weights_complete_reasons(tmp_path):
    assert md.weights_complete(tmp_path / "nope") == (False, "missing")
    d = _model(tmp_path, "m", shards=())
    assert md.weights_complete(d) == (False, "no *.safetensors weights")
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}})
    )
    assert md.weights_complete(d) == (False, "2 weight shard(s) missing")
    (d / "s1.safetensors").write_bytes(b"x")
    (d / "s2.safetensors").write_bytes(b"x")
    assert md.weights_complete(d) == (True, "complete")


def test_model_type_name_never_raises(tmp_path):
    assert md.model_type_name(tmp_path / "missing") in {"LLM", "UNKNOWN"}


def test_retrieval_and_omni_rules_live_in_engine_kind():
    assert ek.retrieval_kind_from_path("/m/Qwen3-Reranker-4B") == "reranker"
    assert ek.retrieval_kind_from_path("/m/Qwen3-Embedding-4B") == "embedding"
    assert ek.retrieval_kind_from_path("/m/Qwen3-8B") is None
    assert ek.is_omni_config({"thinker_config": {"audio_config": {"d": 1}}})
    assert ek.is_omni_config({"model_type": "qwen3_omni_moe"})
    assert not ek.is_omni_config({"model_type": "llama"})


def test_openrouter_aliases_are_public():
    assert isinstance(model_card.OPENROUTER_ALIASES, dict)


def test_a_config_only_download_is_not_registered(tmp_path):
    """12-15: a metadata-only checkpoint (index, no shards) was registered and offered in the console's chat menu as a
    0 GB model that cannot load. The local inventory still lists it as incomplete (test_admin_models)."""
    import json

    from yunshu_engine.model_discovery import discover_models

    meta = tmp_path / "Qwen4-35B-A3B-meta"
    meta.mkdir()
    (meta / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (meta / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}})
    )
    assert "Qwen4-35B-A3B-meta" not in discover_models(tmp_path)
    (meta / "model-00001-of-00002.safetensors").write_bytes(
        b"x"
    )  # a download in progress registers
    assert "Qwen4-35B-A3B-meta" in discover_models(tmp_path)
