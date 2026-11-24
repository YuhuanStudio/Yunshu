"""The KV reserve exemption was a hard-coded (TTS, ASR) tuple in three places of model_manager, so image /
embedding / rerank / classifier / decision models were admitted with a 25% KV reserve they never use.
``ModelType.needs_kv`` is the one capability the load check, fit_check and console_impact read."""

from __future__ import annotations

import pytest

from yunshu_engine.model_manager import ModelManager, ModelType

GB = 1 << 30
KV = {ModelType.LLM, ModelType.VLM, ModelType.STS, ModelType.OCR}


def _manager(mt: ModelType) -> ModelManager:
    m = ModelManager(max_memory_bytes=100 * GB, kv_reserve_ratio=0.25)
    m.register_model("x", "/nonexistent", estimated_bytes=10 * GB, model_type=mt)
    return m


@pytest.mark.parametrize("mt", list(ModelType))
def test_every_modality_reserve_follows_needs_kv(mt):
    assert mt.needs_kv is (mt in KV)
    want = int(2.5 * GB) if mt in KV else 0
    m = _manager(mt)
    fc = m.fit_check("x")
    assert fc["kv_reserve_bytes"] == want
    assert fc["needed_bytes"] == 10 * GB + want
    assert m._kv_reserve_bytes(m._entries["x"]) == want


@pytest.mark.parametrize("mt", list(ModelType))
def test_console_impact_uses_the_same_reserve(mt):
    # 10.4 GB budget: 10 GB of weights fits only when no 2.5 GB KV reserve is added
    m = ModelManager(max_memory_bytes=int(10.4 * GB), kv_reserve_ratio=0.25)
    m.register_model("x", "/nonexistent", estimated_bytes=10 * GB, model_type=mt)
    assert m.console_impact("x")["load"]["blocked"] is (mt in KV)
    assert m.fit_check("x")["verdict"] == ("wont_fit" if mt in KV else "tight")
