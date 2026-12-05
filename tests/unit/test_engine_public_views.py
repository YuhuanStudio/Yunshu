"""Engine's public read accessors used by routers (no private attribute reads in the gateway)."""

from __future__ import annotations

from yunshu_engine.engine import Engine


def _eng(cfg):
    e = Engine.__new__(Engine)
    e._config = cfg
    return e


def test_context_limit_and_hidden_size_read_the_config_or_its_text_config():
    assert (
        _eng({"max_position_embeddings": 4096, "hidden_size": 64}).context_limit()
        == 4096
    )
    nested = {"text_config": {"max_position_embeddings": 8192, "hidden_size": 128}}
    assert _eng(nested).context_limit() == 8192 and _eng(nested).hidden_size() == 128
    thinker = {"thinker_config": {"text_config": {"context_length": 32768}}}
    assert _eng(thinker).context_limit() == 32768


def test_unknown_values_are_zero_and_none():
    assert _eng({}).context_limit() == 0 and _eng({}).hidden_size() is None


def test_tokenizer_and_model_views_are_none_before_load():
    e = Engine.__new__(Engine)
    assert e.tokenizer is None and e.hf_model is None
    e._tokenizer, e._model = "t", "m"
    assert e.tokenizer == "t" and e.hf_model == "m"


def test_a_missing_mtp_head_is_counted_not_only_logged():
    from yunshu_engine import fallbacks
    from yunshu_engine.runner_build import note_missing_mtp_head

    before = fallbacks.counts().get("mtp_head_missing", {}).get("count", 0)
    note_missing_mtp_head(None)  # a head was found: nothing to count
    assert fallbacks.counts().get("mtp_head_missing", {}).get("count", 0) == before
    note_missing_mtp_head("no mtp.* tensors in the checkpoint")
    assert fallbacks.counts()["mtp_head_missing"]["count"] == before + 1


def test_a_user_switch_off_is_not_counted_as_a_missing_mtp_head():
    from types import SimpleNamespace

    from yunshu_engine import fallbacks
    from yunshu_engine.runner_build import note_drafting_off

    before = fallbacks.counts().get("mtp_head_missing", {}).get("count", 0)
    note_drafting_off(SimpleNamespace(reason="YUNSHU_DRAFT=off"), "no mtp.* tensors")
    assert fallbacks.counts().get("mtp_head_missing", {}).get("count", 0) == before
    note_drafting_off(SimpleNamespace(reason="no drafter declared"), "no mtp.* tensors")
    assert fallbacks.counts()["mtp_head_missing"]["count"] == before + 1
